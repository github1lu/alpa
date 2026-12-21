"""Compare a CPU singleton pre-sharding estimate with the actual Python emitter."""
from dataclasses import replace
from time import perf_counter
import json

from jax import core, linear_util as lu
import jax.numpy as jnp
import numpy as np

from alpa import AutoShardingOption, ManualLayerOption, ManualStageOption
from alpa.device_mesh import VirtualPhysicalMesh
from alpa.pipeline_parallel import compile_executable as compiler
from alpa.pipeline_parallel.schedules import create_pipeline_schedule
from alpa.pipeline_parallel.zb_joint import UnsupportedGraph, search
from alpa.pipeline_parallel.zb_logical_memory import singleton_logical_peaks
from alpa.util import GradFuncTransformContext, trace_jaxpr_with_micro_batch
from study_joint_cpu_cap_holdout import model, momentum_step
from test_joint_cpu_live_bytes import logical_bytes
from test_joint_cpu_numerical import compile_case, interpret


def run():
    total, errors = 0, []
    for case, (widths, batches) in enumerate((
            ((4, 6, 3, 5), 3), ((3, 7, 5, 3), 4), ((5, 3, 9, 4), 5))):
        widths = tuple(zip(widths, widths[1:]))
        n = len(widths)
        shapes = widths * 2 + ((7 * batches, widths[0][0]),)
        inputs = tuple(core.ShapedArray(s, jnp.float32) for s in shapes)
        donated = (True,) * (2 * n) + (False,)
        batch = (False,) * (2 * n) + (True,)
        rng = np.random.default_rng(21001 + case)
        args = tuple(jnp.asarray(rng.normal(0, .2, s), dtype=jnp.float32) for s in shapes)
        with GradFuncTransformContext(ManualLayerOption().transform):
            micro, size = trace_jaxpr_with_micro_batch(lu.wrap_init(momentum_step), batch, batches, inputs)
            full, _ = trace_jaxpr_with_micro_batch(lu.wrap_init(momentum_step), batch, 1, inputs)
        for cut in range(1, n):
            placement = ManualStageOption([list(range(cut)), list(range(cut, n))],
                                          [(1, 1)] * 2, [(1, 1)] * 2, [{}, {}])
            mesh = VirtualPhysicalMesh([0], [{"NodeManagerAddress": "127.0.0.1"}], 2)
            pipeline = compiler._prepare_pipeline(
                micro, full, size, donated, mesh, batches, "zero_bubble",
                AutoShardingOption(), placement, joint_graph=True)
            graph = model("cut", pipeline, batches, ((10, 0, 1), (1, 1, 6)), (0, 0))
            local = search({"cut": graph}, {"cut": ()}, ("cut",), budget=8)
            orders = [s.order for s in local.scores]
            if case == 0 and cut == 1:
                # Enumerate the reference fixture to enrich the exact-cap check.
                orders = [s.order for s in search({"cut": graph}, {"cut": ()}, ("cut",)).scores]
            for index, order in enumerate(orders):
                timer = perf_counter()
                schedule = create_pipeline_schedule("zero_bubble", pipeline.dependency,
                                                    pipeline.meshes, pipeline.apply_grad_placement,
                                                    batches, joint_order=order)
                predicted = singleton_logical_peaks(pipeline, schedule, batch)
                estimate_seconds = perf_counter() - timer
                timer = perf_counter()
                config, stages = compile_case(micro, full, size, donated, batch,
                                              replace(placement, zero_bubble_order=order), batches)
                _, actual = logical_bytes(config, args)
                emitter_seconds = perf_counter() - timer
                delta = {m: predicted[m] - actual[m] for m in actual}
                errors.extend(delta.values())
                total += 1
                exact_fits = all(predicted[m] <= actual[m] for m in actual)
                strict_reject = predicted[1] > actual[1] - 1
                if case == 0 and cut == 1 and actual == {0: 1632, 1: 1348}:
                    numerical, _ = interpret(config, stages, args)
                    for got, reference in zip(numerical, momentum_step(*args)):
                        np.testing.assert_allclose(got, reference, atol=2e-7, rtol=2e-6)
                print(json.dumps(dict(fixture=case, cut=cut, order=index, estimate=predicted,
                                      emitted=actual, delta=delta, estimate_s=estimate_seconds,
                                      emitter_s=emitter_seconds, exact_fits=exact_fits,
                                      strict_reject=strict_reject)), flush=True)
            for unsupported in (replace(pipeline, allreduce_groups=[([0, 1], object())]),
                                replace(pipeline, concat_vars_mapping={object(): object()})):
                try:
                    singleton_logical_peaks(unsupported, schedule, batch)
                except UnsupportedGraph:
                    pass
                else:
                    raise AssertionError("Unsupported graph entered singleton estimator")
    print(json.dumps(dict(orders=total, min_error=min(errors), max_error=max(errors),
                          exact_device_estimates=errors.count(0))), flush=True)
    assert not any(errors)


if __name__ == "__main__":
    run()
