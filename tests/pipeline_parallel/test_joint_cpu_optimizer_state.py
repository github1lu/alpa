"""Stress emitted CPU streams with optimizer state and four microbatches."""
import unittest

from jax import core, linear_util as lu
import jax.numpy as jnp
import numpy as np

from alpa import (JointZeroBubbleCandidate, JointZeroBubbleStageOption, ManualLayerOption,
                  ManualStageOption, mark_pipeline_boundary, value_and_grad)
from alpa.util import GradFuncTransformContext, trace_jaxpr_with_micro_batch
from test_joint_cpu_numerical import compile_case, interpret


def momentum_step(w0, w1, w2, m0, m1, m2, data):
    def loss(left, middle, right):
        hidden = jnp.tanh(data @ left)
        mark_pipeline_boundary()
        hidden = jnp.tanh(hidden @ middle)
        mark_pipeline_boundary()
        return jnp.mean((hidden @ right) ** 2)

    weights = w0, w1, w2
    _, gradients = value_and_grad(loss, argnums=(0, 1, 2))(*weights)
    momentum = tuple(.8 * v + g for v, g in zip((m0, m1, m2), gradients))
    return tuple(w - .1 * m for w, m in zip(weights, momentum)) + momentum


class JointCpuOptimizerStateTest(unittest.TestCase):
    def test_momentum_and_fault_controls(self):
        shapes = ((3, 4), (4, 5), (5, 2)) * 2 + ((12, 3),)
        avals = tuple(core.ShapedArray(shape, jnp.float32) for shape in shapes)
        is_batch = (False,) * 6 + (True,)
        donated = (True,) * 6 + (False,)
        with GradFuncTransformContext(ManualLayerOption().transform):
            micro, size = trace_jaxpr_with_micro_batch(lu.wrap_init(momentum_step), is_batch, 4, avals)
            full, _ = trace_jaxpr_with_micro_batch(lu.wrap_init(momentum_step), is_batch, 1, avals)

        options = {
            "A": ManualStageOption([[0], [1, 2]], [(1, 1)] * 2, [(1, 1)] * 2, [{}, {}]),
            "B": ManualStageOption([[0, 1], [2]], [(1, 1)] * 2, [(1, 1)] * 2, [{}, {}]),
        }
        profiles = {"A": ((10, 0, 1), (1, 1, 6)), "B": ((1, 0, 1), (1, 1, 1))}
        expensive = ((20, 0, 5), (10, 10, 10))

        for winner in options:
            with self.subTest(winner=winner):
                candidates = tuple(JointZeroBubbleCandidate(
                    key, options[key], profiles[key] if key == winner else expensive, (1, 0),
                    update_seconds=(1, 1)) for key in reversed(options))
                variants = {}
                for arm, option in (("greedy", options[winner]),
                                    ("joint", JointZeroBubbleStageOption(candidates))):
                    variants[arm] = compile_case(micro, full, size, donated, is_batch, option, 4)
                joint_config, joint_stages = variants["joint"]
                self.assertEqual(joint_config.manual_stage_option.forward_stage_layer_ids,
                                 options[winner].forward_stage_layer_ids)
                if winner == "A":
                    self.assertNotEqual(joint_config.schedule.schedules,
                                        variants["greedy"][0].schedule.schedules)

                rng = np.random.default_rng(11403)
                initial = tuple(jnp.asarray(rng.normal(0, .2, shape), dtype=jnp.float32)
                                for shape in shapes[:-1])
                ref = initial
                states = {arm: initial for arm in variants}
                for step in range(3):
                    data = jnp.asarray(rng.normal(size=shapes[-1]), dtype=jnp.float32)
                    ref = momentum_step(*ref, data)
                    if step == 0:
                        stale, _ = interpret(joint_config, joint_stages, (*initial, data),
                                             fault="stale")
                        max_error = max(float(np.max(np.abs(a - b))) for a, b in zip(stale, ref))
                        self.assertGreater(max_error, 2e-7)
                        with self.assertRaisesRegex(AssertionError, "Deadlock"):
                            interpret(joint_config, joint_stages, (*initial, data), fault="drop")
                        print(f"cut={winner} stale_max_abs={max_error:.9g} dropped_message=deadlock")
                    for arm, (config, stages) in variants.items():
                        states[arm], transfers = interpret(config, stages, (*states[arm], data))
                        self.assertEqual(len(transfers), 2)
                        self.assertEqual([len(items) for items in transfers.values()], [4, 4])
                        self.assertEqual(len(states[arm]), len(ref))
                        errors = []
                        for actual, expected in zip(states[arm], ref):
                            self.assertEqual(actual.shape, expected.shape)
                            np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=2e-6)
                            errors.append(float(np.max(np.abs(actual - expected))))
                        print(f"cut={winner} arm={arm} step={step} outputs={len(errors)} "
                              f"max_abs={max(errors):.9g} channels={len(transfers)}")
