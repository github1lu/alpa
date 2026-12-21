"""Numerical and donation coverage for the singleton logical peak estimator."""
from dataclasses import replace
import unittest

from jax import core, linear_util as lu
import jax.numpy as jnp
import numpy as np

from alpa import AutoShardingOption, ManualLayerOption, ManualStageOption
from alpa.device_mesh import VirtualPhysicalMesh
from alpa.pipeline_parallel import compile_executable as compiler
from alpa.pipeline_parallel.schedules import create_pipeline_schedule
from alpa.pipeline_parallel.zb_joint import UnsupportedGraph, select_compiler_pair
from alpa.pipeline_parallel.zb_logical_memory import singleton_logical_peaks
from alpa.util import GradFuncTransformContext, trace_jaxpr_with_micro_batch
from study_joint_cpu_cap_holdout import model, momentum_step
from test_joint_cpu_live_bytes import logical_bytes
from test_joint_cpu_numerical import interpret
from test_joint_cpu_preshard_outputs import emit


class JointCpuPreshardDonationTest(unittest.TestCase):
    def test_outputs_and_donation_across_fresh_shape(self):
        shapes = ((7, 3), (3, 5), (5, 2)) * 2 + ((28, 7),)
        avals = tuple(core.ShapedArray(s, jnp.float32) for s in shapes)
        batch = (False,) * 6 + (True,)
        placement = ManualStageOption([[0], [1, 2]], [(1, 1)] * 2, [(1, 1)] * 2, [{}, {}])
        rng = np.random.default_rng(23219)
        args = tuple(jnp.asarray(rng.normal(0, .25, s), dtype=jnp.float32) for s in shapes)
        expected_state = momentum_step(*args)
        # Stage zero produces tanh(data @ w0), and only the fourth microbatch's
        # value is returned by this structural output augmentation.
        expected_activation = jnp.tanh(args[-1][-7:] @ args[0])
        with GradFuncTransformContext(ManualLayerOption().transform):
            micro, size = trace_jaxpr_with_micro_batch(lu.wrap_init(momentum_step), batch, 4, avals)
            full, _ = trace_jaxpr_with_micro_batch(lu.wrap_init(momentum_step), batch, 1, avals)
        for donation in ((True, False, True, False, True, False, False), (False,) * 7):
            with self.subTest(donation=donation):
                mesh = VirtualPhysicalMesh([0], [{"NodeManagerAddress": "127.0.0.1"}], 2)
                pipeline = compiler._prepare_pipeline(
                    micro, full, size, donation, mesh, 4, "zero_bubble", AutoShardingOption(),
                    placement, joint_graph=True)
                activation, = set(pipeline.stages[0].outvars) & set(pipeline.stages[3].invars)
                expected = (*expected_state, expected_activation)
                pipeline = replace(pipeline, global_outvars=[*pipeline.global_outvars, activation])
                graph = model("A", pipeline, 4, ((10, 0, 1), (1, 1, 6)), (0, 0))
                selected = select_compiler_pair({"A": graph}, 64).order
                self.assertNotEqual(selected, graph.existing_order)
                for name, order in (("greedy", graph.existing_order), ("selected", selected)):
                    schedule = create_pipeline_schedule(
                        "zero_bubble", pipeline.dependency, pipeline.meshes,
                        pipeline.apply_grad_placement, 4, joint_order=order)
                    config = emit(pipeline, schedule, batch)
                    predicted = singleton_logical_peaks(pipeline, schedule, batch)
                    _, observed = logical_bytes(config, args)
                    self.assertEqual(predicted, observed)
                    for mesh_id in observed:
                        tightened = {**observed, mesh_id: observed[mesh_id] - 1}
                        self.assertFalse(all(predicted[m] <= tightened[m] for m in predicted))
                    self.assertEqual(config.output_placement_specs[-1].mesh_ids, (0,))
                    actual, _ = interpret(config, pipeline.stages, args)
                    self.assertEqual(len(actual), len(expected))
                    for got, reference in zip(actual, expected):
                        np.testing.assert_allclose(got, reference, atol=2e-7, rtol=2e-6)
                    print(f"donation={donation} order={name} peaks={predicted} outputs={len(actual)}")
                for invalid in (replace(pipeline, global_outvars=[*pipeline.global_outvars, activation]),
                                replace(pipeline, donate_invars=pipeline.donate_invars[:-1])):
                    with self.assertRaises(UnsupportedGraph):
                        singleton_logical_peaks(invalid, schedule, batch)
