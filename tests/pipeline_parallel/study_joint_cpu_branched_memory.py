"""Differential singleton peak oracle for executable cross-mesh fan-out."""
from dataclasses import replace
import json

from jax import core, linear_util as lu
import jax.numpy as jnp
import numpy as np

from alpa import (AutoShardingOption, ManualLayerOption, ManualStageOption,
                  mark_pipeline_boundary, value_and_grad)
from alpa.device_mesh import VirtualPhysicalMesh
from alpa.pipeline_parallel import compile_executable as compiler
from alpa.pipeline_parallel.zb_joint import search
from alpa.pipeline_parallel.zb_logical_memory import singleton_logical_peaks
from alpa.util import GradFuncTransformContext, trace_jaxpr_with_micro_batch
from study_joint_cpu_cap_holdout import model
from test_joint_cpu_live_bytes import logical_bytes
from test_joint_cpu_numerical import compile_case, interpret


def branched_step(w0, w1, w2, m0, m1, m2, data):
    def loss(left, right, branch):
        projected = data @ left
        side_a = jnp.tanh(projected)
        side_b = jnp.cos(projected)
        mark_pipeline_boundary()
        return jnp.mean((side_a @ right + side_b @ branch) ** 2)

    params = w0, w1, w2
    _, gradients = value_and_grad(loss, argnums=(0, 1, 2))(*params)
    momentum = tuple(.8 * previous + grad for previous, grad in zip((m0, m1, m2), gradients))
    return tuple(w - .1 * v for w, v in zip(params, momentum)) + momentum


def run():
    total = mismatch = 0
    errors = []
    for case, (width_in, width_hidden, width_out, rows) in enumerate(((5, 4, 3, 16), (3, 7, 2, 28))):
        shapes = ((width_in, width_hidden), (width_hidden, width_out),
                  (width_hidden, width_out)) * 2 + ((rows, width_in),)
        avals = tuple(core.ShapedArray(s, jnp.float32) for s in shapes)
        rng = np.random.default_rng(25109 + case)
        args = tuple(jnp.asarray(rng.normal(0, .2, s), dtype=jnp.float32) for s in shapes)
        reference = branched_step(*args)
        batch = (False,) * 6 + (True,)
        placement = ManualStageOption([[0], [1]], [(1, 1)] * 2, [(1, 1)] * 2, [{}, {}])
        with GradFuncTransformContext(ManualLayerOption().transform):
            micro, size = trace_jaxpr_with_micro_batch(lu.wrap_init(branched_step), batch, 4, avals)
            full, _ = trace_jaxpr_with_micro_batch(lu.wrap_init(branched_step), batch, 1, avals)
        for mask in ((True, False, True, False, True, False, False), (False,) * 7):
            mesh = VirtualPhysicalMesh([0], [{"NodeManagerAddress": "127.0.0.1"}], 2)
            pipeline = compiler._prepare_pipeline(
                micro, full, size, mask, mesh, 4, "zero_bubble", AutoShardingOption(),
                placement, joint_graph=True)
            shared = (set(pipeline.stages[0].outvars) & set(pipeline.stages[1].invars) &
                      set(pipeline.stages[3].invars))
            assert len(shared) >= 2, "Fixture lost the intended cross-mesh fan-out"
            graph = model("branch", pipeline, 4, ((10, 0, 1), (1, 1, 6)), (0, 0))
            reachable = search({"branch": graph}, {"branch": ()}, ("branch",), budget=64)
            assert reachable.termination == "frontier_exhausted"
            for index, score in enumerate(reachable.scores):
                config, stages = compile_case(micro, full, size, mask, batch,
                                              replace(placement, zero_bubble_order=score.order), 4)
                predicted = singleton_logical_peaks(pipeline, config.schedule, batch)
                _, observed = logical_bytes(config, args)
                signed = {m: predicted[m] - observed[m] for m in observed}
                mismatch += any(signed.values())
                errors.extend(signed.values())
                total += 1
                actual, _ = interpret(config, stages, args)
                assert len(actual) == len(reference)
                max_abs = 0.
                for result, expected in zip(actual, reference):
                    np.testing.assert_allclose(result, expected, rtol=2e-6, atol=2e-7)
                    max_abs = max(max_abs, float(np.max(np.abs(result - expected))))
                cap_results = {str(m): all(predicted[i] <= observed[i] - (i == m)
                                           for i in predicted) for m in observed}
                print(json.dumps(dict(case=case, mask=mask, index=index, shared=len(shared),
                                      predicted=predicted, emitted=observed, delta=signed,
                                      cap_exact=all(predicted[i] <= observed[i] for i in predicted),
                                      cap_minus_one_fits=cap_results, max_abs=max_abs)))
    print(json.dumps(dict(orders=total, mismatches=mismatch, min=min(errors), max=max(errors))))
    assert mismatch == 0


if __name__ == "__main__":
    run()
