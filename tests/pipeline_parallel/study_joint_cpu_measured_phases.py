"""Measure synchronized eager CPU phases on a fresh branched fixture."""
from collections import defaultdict
from dataclasses import replace
from itertools import product
import argparse
import json
from random import Random
from statistics import median
from time import perf_counter_ns

import jax
from jax import core, linear_util as lu
import jax.numpy as jnp
import numpy as np

from alpa import (AutoShardingOption, JointZeroBubbleCandidate, JointZeroBubbleStageOption,
                  ManualLayerOption, ManualStageOption)
from alpa.device_mesh import VirtualPhysicalMesh
from alpa.pipeline_parallel import compile_executable as compiler
from alpa.pipeline_parallel.zb_joint import build_problem, evaluate, search
from alpa.pipeline_parallel.zero_bubble import schedule_tasks
from alpa.pipeline_parallel.primitive_def import pipeline_p
from alpa.util import GradFuncTransformContext, trace_jaxpr_with_micro_batch
from study_joint_cpu_branched_cut_switch import update
from study_joint_cpu_cap_holdout import model
from test_joint_cpu_live_bytes import logical_bytes
from test_joint_cpu_numerical import compile_case, interpret


def synchronize(outputs):
    for value in outputs:
        if hasattr(value, "block_until_ready"):
            value.block_until_ready()


def phase_measure(function, args):
    start = perf_counter_ns()
    for _ in range(5):
        synchronize(function(*args))
    return (perf_counter_ns() - start) // 5


def timed_functions(inputs, compiled):
    if compiled:
        from jax.interpreters import mlir
        mlir.register_lowering(pipeline_p, lambda ctx, *arrays, **kwargs: arrays,
                               platform="cpu")
    kernels, floors = {}, {}
    for key, (jaxpr, operands) in inputs.items():
        def eager(*args, jaxpr=jaxpr):
            return tuple(core.eval_jaxpr(jaxpr.jaxpr, jaxpr.consts, *args))

        function = jax.jit(eager) if compiled else eager
        if compiled:
            expected = eager(*operands)
            actual = function(*operands)
            assert len(actual) == len(expected)
            for got, ref in zip(actual, expected):
                np.testing.assert_allclose(got, ref, rtol=2e-6, atol=2e-7)
            identity = jax.jit(lambda *args: args)
            for _ in range(4):
                synchronize(identity(*operands))
            floors[key] = identity
        for _ in range(4):
            synchronize(function(*operands))
        kernels[key] = function
    return kernels, floors


def payload_bytes(pipeline, direction):
    source, dest = (0, 1) if direction == 0 else (1, 0)
    # Singleton schedule ownership is F0,F1,B1,W1,BW0, and then apply stages.
    owners = (0, 1, 1, 1, 0) + tuple(pipeline.apply_grad_placement[i]
                                     for i in sorted(pipeline.apply_grad_placement))
    tensor_vars = set()
    for producer, outputs in enumerate(pipeline.stages):
        for consumer, inputs in enumerate(pipeline.stages):
            if (owners[producer], owners[consumer]) != (source, dest):
                continue
            if pipeline.dependency[consumer, producer]:
                tensor_vars.update(set(outputs.outvars) & set(inputs.invars))
    return sum(v.aval.dtype.itemsize * int(np.prod(v.aval.shape)) for v in tensor_vars)


def copy_measure(n_bytes):
    payload = np.arange(n_bytes, dtype=np.uint8)
    for _ in range(4):
        payload.copy()
    values = []
    for _ in range(7):
        start = perf_counter_ns()
        for _ in range(50):
            payload.copy()
        values.append((perf_counter_ns() - start) // 50)
    return values


def run(*, compiled=False):
    shapes = ((6, 11), (11, 4), (11, 4), (4, 3), (4, 3)) * 2 + ((32, 6),)
    avals = tuple(core.ShapedArray(shape, jnp.float32) for shape in shapes)
    batch = (False,) * 10 + (True,)
    donate = (True, False) * 5 + (False,)
    rng = np.random.default_rng(32511)
    args = tuple(jnp.asarray(rng.normal(0, .2, shape), dtype=jnp.float32) for shape in shapes)
    expected = update(*args)
    placements = {name: ManualStageOption(layers, [(1, 1)] * 2, [(1, 1)] * 2, [{}, {}])
                  for name, layers in (("A", [[0], [1, 2]]), ("B", [[0, 1], [2]]))}
    with GradFuncTransformContext(ManualLayerOption().transform):
        micro, size = trace_jaxpr_with_micro_batch(lu.wrap_init(update), batch, 4, avals)
        full, _ = trace_jaxpr_with_micro_batch(lu.wrap_init(update), batch, 1, avals)
    pipelines, inputs, tables = {}, {}, {}
    for name, placement in placements.items():
        mesh = VirtualPhysicalMesh([0], [{"NodeManagerAddress": "127.0.0.1"}], 2)
        pipeline = pipelines[name] = compiler._prepare_pipeline(
            micro, full, size, donate, mesh, 4, "zero_bubble", AutoShardingOption(),
            placement, joint_graph=True)
        cfg, stages = compile_case(micro, full, size, donate, batch, placement, 4)

        def observe(index, jaxpr, operands):
            inputs.setdefault((name, index), (jaxpr, operands))

        interpret(cfg, stages, args, observe_stage=observe)
        assert len([entry for entry in inputs if entry[0] == name]) == len(pipeline.stages)
        graph = model(name, pipeline, 4, ((1, 0, 1), (1, 1, 1)), (0, 0))
        neighborhood = search({name: graph}, {name: ()}, (name,), budget=64)
        assert neighborhood.termination == "frontier_exhausted"
        table = tables[name] = {}
        for score in neighborhood.scores:
            cfg, _ = compile_case(micro, full, size, donate, batch,
                                  replace(placement, zero_bubble_order=score.order), 4)
            _, peaks = logical_bytes(cfg, args)
            table[score.order] = tuple(peaks[i] for i in range(2))
            print(json.dumps(dict(cut=name, order=score.order, peaks=table[score.order])))
    kernels, floors = timed_functions(inputs, compiled)
    values = defaultdict(list)
    floor_values = defaultdict(list)
    pairing = Random(32511)
    for round_id in range(7):
        keys = list(inputs)
        pairing.shuffle(keys)
        for key in keys:
            operands = inputs[key][1]
            value = phase_measure(kernels[key], operands)
            values[key].append(value)
            row = dict(round=round_id, cut=key[0], stage=key[1], ns=value)
            if compiled:
                floor = phase_measure(floors[key], operands)
                floor_values[key].append(floor)
                row["identity_ns"] = floor
            print(json.dumps(row), flush=True)

    copy_samples = {}
    for name, p in pipelines.items():
        sizes = tuple(payload_bytes(p, d) for d in (0, 1))
        copy_samples[name] = tuple(copy_measure(size) for size in sizes)
        print(json.dumps(dict(copy_cut=name, directional_bytes=sizes,
                              copy_ns=copy_samples[name])), flush=True)
    mesh0 = max(peak[0] for table in tables.values() for peak in table.values())
    caps = []
    for mesh1 in sorted({peak[1] for table in tables.values() for peak in table.values()}):
        allowed = {n: sum(p[1] <= mesh1 for p in t.values()) for n, t in tables.items()}
        if all(allowed.values()) and any(allowed[n] < len(tables[n]) for n in allowed):
            caps.append((mesh0, mesh1))
    assert caps
    summaries = []
    timing_modes = ("raw", "floor_adjusted") if compiled else ("raw",)
    for round_id, lag_policy, timing in product(range(8), ("zero", "memcpy"), timing_modes):
        rankings, candidates = [], []
        for name, pipeline in pipelines.items():
            pick = lambda seq: int(median(seq)) if round_id == 7 else seq[round_id]
            duration = {stage: pick(values[name, stage]) for stage in range(len(pipeline.stages))}
            if timing == "floor_adjusted":
                duration = {stage: max(0, value - pick(floor_values[name, stage]))
                            for stage, value in duration.items()}
            phases = ((duration[0], 0, duration[4]), (duration[1], duration[2], duration[3]))
            tail = [0, 0]
            for stage, mesh in pipeline.apply_grad_placement.items():
                tail[mesh] = duration[stage]
            delays = (0, 0) if lag_policy == "zero" else tuple(pick(s) for s in copy_samples[name])
            graph = build_problem(name, phases, 4, (delays,), schedule_tasks,
                                  dependency=pipeline.dependency, updates=tuple(
                                      (i, m, tail[m]) for i, m in pipeline.apply_grad_placement.items()))
            rankings.extend((evaluate(graph, order).time, name, order) for order in tables[name])
            seconds = tuple(tuple(value * 1e-9 for value in row) for row in phases)
            candidates.append(JointZeroBubbleCandidate(
                name, placements[name], seconds, (1, 0),
                transfer_seconds=(tuple(v * 1e-9 for v in delays),),
                update_seconds=tuple(v * 1e-9 for v in tail)))
        rankings.sort()
        free = {name: next(t for t, cut, _ in rankings if cut == name) for name in pipelines}
        for cap in caps:
            allowed = [r for r in rankings if all(
                x <= y for x, y in zip(tables[r[1]][r[2]], cap))]
            capped = {name: next(t for t, cut, _ in allowed if cut == name) for name in pipelines}
            reversal = (free["A"] - free["B"]) * (capped["A"] - capped["B"]) < 0
            data = dict(round=round_id if round_id < 7 else "median", lag_policy=lag_policy,
                        caps=cap, free_ns=free, capped_ns=capped, strict=reversal)
            if compiled:
                data["timing"] = timing
            summaries.append(data)
            print(json.dumps(data), flush=True)
            if round_id == 7:
                cfg, stages = compile_case(
                    micro, full, size, donate, batch, JointZeroBubbleStageOption(
                        tuple(candidates), 64, cap, estimate_singleton_memory=True), 4)
                selected = next(n for n, placement in placements.items() if
                                placement.forward_stage_layer_ids ==
                                cfg.manual_stage_option.forward_stage_layer_ids)
                order = cfg.schedule.joint_order
                winner_time = next(t for t, n, o in allowed if (n, o) == (selected, order))
                assert winner_time == allowed[0][0]
                _, peaks = logical_bytes(cfg, args)
                assert tuple(peaks[m] for m in range(2)) == tables[selected][order]
                actual, _ = interpret(cfg, stages, args)
                assert len(actual) == len(expected)
                for found, target in zip(actual, expected):
                    np.testing.assert_allclose(found, target, rtol=2e-6, atol=2e-7)
    print(json.dumps(dict(summary=len(summaries), strict_rounds=sum(r["strict"] for r in summaries))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiled", action="store_true")
    run(compiled=parser.parse_args().compiled)
