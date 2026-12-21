"""Score all FIFO and credit orders against archived CPU profiles."""
import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
from statistics import median
import sys

from jax import core, linear_util as lu
import jax.numpy as jnp
import numpy as np

from alpa import AutoShardingOption, ManualLayerOption, ManualStageOption
from alpa.device_mesh import VirtualPhysicalMesh
from alpa.pipeline_parallel import compile_executable as compiler
from alpa.pipeline_parallel.schedules import create_pipeline_schedule
from alpa.pipeline_parallel.zb_joint import InvalidOrder, evaluate
from alpa.pipeline_parallel.zb_logical_memory import singleton_logical_peaks
from alpa.util import GradFuncTransformContext, trace_jaxpr_with_micro_batch
from study_joint_cpu_branched_cut_switch import update
from study_joint_cpu_cap_critical import graph, minimum, raw_data, scores
from test_joint_cpu_live_bytes import logical_bytes
from test_joint_cpu_numerical import compile_case, interpret

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmark/zero_bubble"))
from zb_joint_reference import local_orders


def enumerate_peaks(name, pipeline, flags, archived):
    problem = graph(name, pipeline, dict.fromkeys(range(len(pipeline.stages)), 1), (0, 0))
    spaces = tuple(tuple(local_orders(mesh, 4, 2)) for mesh in range(2))
    assert tuple(map(len, spaces)) == (8, 89)
    table = {}
    invalid = 0
    for order in product(*spaces):
        try:
            evaluate(problem, order)
        except InvalidOrder:
            invalid += 1
            continue
        schedule = create_pipeline_schedule("zero_bubble", pipeline.dependency,
                                            pipeline.meshes, pipeline.apply_grad_placement,
                                            4, joint_order=order)
        peaks = singleton_logical_peaks(pipeline, schedule, flags)
        table[order] = tuple(peaks[i] for i in range(2))
        print(json.dumps(dict(cut=name, order=order, peaks=table[order])))
    assert all(table[order] == peak for order, peak in archived.items())
    print(json.dumps(dict(cut=name, legal=len(table), rejected=invalid, archived=len(archived))))
    return table


def make_fixture():
    shapes = ((6, 11), (11, 4), (11, 4), (4, 3), (4, 3)) * 2 + ((32, 6),)
    flags = (False,) * 10 + (True,)
    donated = (True, False) * 5 + (False,)
    avals = tuple(core.ShapedArray(s, jnp.float32) for s in shapes)
    rng = np.random.default_rng(32511)
    args = tuple(jnp.asarray(rng.normal(0, .2, s), dtype=jnp.float32) for s in shapes)
    expected = update(*args)
    with GradFuncTransformContext(ManualLayerOption().transform):
        micro, size = trace_jaxpr_with_micro_batch(lu.wrap_init(update), flags, 4, avals)
        full, _ = trace_jaxpr_with_micro_batch(lu.wrap_init(update), flags, 1, avals)

    pipelines, placements = {}, {}
    for name, cuts in (("A", [[0], [1, 2]]), ("B", [[0, 1], [2]])):
        placement = placements[name] = ManualStageOption(
            cuts, [(1, 1)] * 2, [(1, 1)] * 2, [{}, {}])
        mesh = VirtualPhysicalMesh([0], [{"NodeManagerAddress": "127.0.0.1"}], 2)
        pipeline = pipelines[name] = compiler._prepare_pipeline(
            micro, full, size, donated, mesh, 4, "zero_bubble",
            AutoShardingOption(), placement, joint_graph=True)

    return micro, full, size, donated, flags, args, expected, pipelines, placements


def run(paths):
    data = [raw_data(p) for p in paths]
    archived = data[0][0]
    assert all(d[0] == archived for d in data)
    micro, full, size, donated, flags, args, expected, pipelines, placements = make_fixture()
    tables = {name: enumerate_peaks(name, pipeline, flags, archived[name])
              for name, pipeline in pipelines.items()}

    verified = set()
    for process, (_, samples, copies, observed) in enumerate(data):
        for record in observed:
            round_id = record["round"]
            pick = (lambda seq: int(median(seq))) if round_id == "median" else (
                lambda seq: seq[round_id])
            policy = record["lag_policy"]
            cap = tuple(record["caps"])
            free, capped = {}, {}
            for name, table in tables.items():
                durations = {i: pick(s) for (n, i), s in samples.items() if n == name}
                lags = (0, 0) if policy == "zero" else tuple(pick(s) for s in copies[name])
                ranking = scores(graph(name, pipelines[name], durations, lags), table)
                restricted = [s for s in ranking if s[1] in archived[name]]
                assert restricted[0][0] == record["free_ns"][name]
                assert minimum(restricted, archived[name], cap)[0][0] == record["capped_ns"][name]
                free[name] = ranking[0][0]
                (capped[name], capped_order), _ = minimum(ranking, table, cap)
                for order in (ranking[0][1], capped_order):
                    if (name, order) in verified:
                        continue
                    cfg, stages = compile_case(
                        micro, full, size, donated, flags,
                        replace(placements[name], zero_bubble_order=order), 4)
                    assert cfg.schedule.joint_order == order
                    _, peaks = logical_bytes(cfg, args)
                    assert tuple(peaks[i] for i in range(2)) == table[order]
                    actual, _ = interpret(cfg, stages, args)
                    assert len(actual) == len(expected)
                    for value, reference in zip(actual, expected):
                        np.testing.assert_allclose(value, reference, rtol=2e-6, atol=2e-7)
                    verified.add((name, order))
            strict = (free["A"] - free["B"]) * (capped["A"] - capped["B"]) < 0
            counts = {name: sum(all(p <= c for p, c in zip(peak, cap))
                                for peak in table.values()) for name, table in tables.items()}
            print(json.dumps(dict(process=process, round=round_id, policy=policy, cap=cap,
                                  free=free, capped=capped, fits=counts, strict=strict,
                                  archived_free=record["free_ns"],
                                  archived_capped=record["capped_ns"])), flush=True)
    print(json.dumps(dict(emitted_and_numerically_verified=len(verified))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compiled_logs", nargs=3, type=Path)
    run(parser.parse_args().compiled_logs)
