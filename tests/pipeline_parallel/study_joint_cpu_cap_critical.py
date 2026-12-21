"""Critical-path and bounded variation checks on frozen compiled CPU profiles."""
import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
from statistics import median

from jax import core, linear_util as lu
import jax.numpy as jnp

from alpa import AutoShardingOption, ManualLayerOption, ManualStageOption
from alpa.device_mesh import VirtualPhysicalMesh
from alpa.pipeline_parallel import compile_executable as compiler
from alpa.pipeline_parallel.zb_joint import build_problem, evaluate
from alpa.pipeline_parallel.zero_bubble import schedule_tasks
from alpa.util import GradFuncTransformContext, trace_jaxpr_with_micro_batch
from study_joint_cpu_branched_cut_switch import update


def actual_graphs():
    shapes = ((6, 11), (11, 4), (11, 4), (4, 3), (4, 3)) * 2 + ((32, 6),)
    batch = (False,) * 10 + (True,)
    avals = tuple(core.ShapedArray(s, jnp.float32) for s in shapes)
    with GradFuncTransformContext(ManualLayerOption().transform):
        micro, size = trace_jaxpr_with_micro_batch(lu.wrap_init(update), batch, 4, avals)
        full, _ = trace_jaxpr_with_micro_batch(lu.wrap_init(update), batch, 1, avals)
    answer = {}
    for name, cuts in (("A", [[0], [1, 2]]), ("B", [[0, 1], [2]])):
        option = ManualStageOption(cuts, [(1, 1)] * 2, [(1, 1)] * 2, [{}, {}])
        mesh = VirtualPhysicalMesh([0], [{"NodeManagerAddress": "127.0.0.1"}], 2)
        answer[name] = compiler._prepare_pipeline(micro, full, size, (True, False) * 5 + (False,),
                                                  mesh, 4, "zero_bubble", AutoShardingOption(), option,
                                                  joint_graph=True)
    return answer


def raw_data(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]
    tables = {"A": {}, "B": {}}
    stages = defaultdict(list)
    copies = {}
    for r in rows:
        if "order" in r:
            order = tuple(tuple(tuple(t) for t in mesh) for mesh in r["order"])
            tables[r["cut"]][order] = tuple(r["peaks"])
        elif "stage" in r:
            stages[r["cut"], r["stage"]].append(r["ns"])
        elif "copy_cut" in r:
            copies[r["copy_cut"]] = r["copy_ns"]
    observed = [r for r in rows if r.get("timing") == "raw"]
    assert len(observed) == 32 and all(len(s) == 7 for s in stages.values())
    return tables, stages, copies, observed


def graph(name, prep, phase, lags):
    return build_problem(
        name, ((phase[0], 0, phase[4]), (phase[1], phase[2], phase[3])),
        4, (lags,), schedule_tasks, dependency=prep.dependency,
        updates=tuple((i, mesh, phase[i]) for i, mesh in prep.apply_grad_placement.items()))


def scores(problem, table):
    return sorted((evaluate(problem, order).time, order) for order in table)


def minimum(ranked, table, cap=None):
    eligible = [r for r in ranked if cap is None or all(
        peak <= limit for peak, limit in zip(table[r[1]], cap))]
    return eligible[0], sum(time == ranked[0][0] for time, _ in eligible)


def critical(problem, order):
    outcome = evaluate(problem, order)
    node = max(outcome.trace, key=lambda v: (outcome.trace[v][1], v))
    chain = []
    while True:
        task_duration = outcome.trace[node][1] - outcome.trace[node][0]
        deps = outcome.parents[node]
        parent = max(deps, key=lambda p: (outcome.trace[p][1] + deps[p], p)) if deps else None
        lag = deps[parent] if parent else 0
        chain.append((node, task_duration, lag))
        if parent is None:
            break
        node = parent
    assert sum(duration + lag for _, duration, lag in chain) == outcome.time
    return list(reversed(chain))


def run(paths):
    data = [raw_data(p) for p in paths]
    tables = data[0][0]
    assert all(d[0] == tables for d in data)
    caps = sorted({tuple(r["caps"]) for r in data[0][3]})
    graphs = actual_graphs()
    for process, (_, samples, copies, observed) in enumerate(data):
        for policy in ("zero", "memcpy"):
            for name in tables:
                durations = {i: int(median(s)) for (n, i), s in samples.items() if n == name}
                delay = (0, 0) if policy == "zero" else tuple(int(median(s)) for s in copies[name])
                problem = graph(name, graphs[name], durations, delay)
                ranked = scores(problem, tables[name])
                for cap in caps:
                    (time, order), surviving = minimum(ranked, tables[name], cap)
                    reference = next(r for r in observed if r["round"] == "median" and
                                     r["lag_policy"] == policy and tuple(r["caps"]) == cap)
                    assert (ranked[0][0], time) == (reference["free_ns"][name], reference["capped_ns"][name])
                    print(json.dumps(dict(process=process, policy=policy, cut=name,
                                          cap=cap, time=time, surviving_optima=surviving,
                                          free_optima=sum(t == ranked[0][0] for t, _ in ranked),
                                          chain=critical(problem, order))), flush=True)

    all_samples = defaultdict(list)
    all_copies = {n: [[], []] for n in tables}
    for _, sampled, copied, _ in data:
        for key, values in sampled.items():
            all_samples[key].extend(values)
        for name, by_direction in copied.items():
            for i, entries in enumerate(by_direction):
                all_copies[name][i].extend(entries)
    for policy, cap in product(("zero", "memcpy"), [None, *caps]):
        corners = {}
        for name in tables:
            extremes = []
            for func in (min, max):
                phases = {i: func(s) for (n, i), s in all_samples.items() if n == name}
                lag = (0, 0) if policy == "zero" else tuple(func(s) for s in all_copies[name])
                extremes.append(minimum(scores(graph(name, graphs[name], phases, lag),
                                               tables[name]), tables[name], cap)[0][0])
            corners[name] = extremes
        low = corners["A"][0] - corners["B"][1]
        high = corners["A"][1] - corners["B"][0]
        for _, _, _, observed in data:
            for record in observed:
                if record["lag_policy"] != policy or (cap is not None and tuple(record["caps"]) != cap):
                    continue
                times = record["free_ns"] if cap is None else record["capped_ns"]
                assert low <= times["A"] - times["B"] <= high
        print(json.dumps(dict(policy=policy, cap=cap, time_box=corners, margin_A_minus_B=[low, high])))

    samples = data[0][1]
    phases = {n: {i: int(median(s)) for (name, i), s in samples.items() if name == n}
              for n in tables}
    b_scores = scores(graph("B", graphs["B"], phases["B"], (0, 0)), tables["B"])
    for cap in caps:
        free_crossings, switches = [], []
        for percent in range(50, 151):
            scaled = {i: (v * percent + 50) // 100 for i, v in phases["A"].items()}
            a_scores = scores(graph("A", graphs["A"], scaled, (0, 0)), tables["A"])
            a_capped, b_capped = (minimum(rs, tables[n], cap)[0][0]
                                  for n, rs in (("A", a_scores), ("B", b_scores)))
            if a_scores[0][0] < b_scores[0][0]:
                free_crossings.append(percent)
                if a_capped > b_capped:
                    switches.append(percent)
        print(json.dumps(dict(scaled_cap=cap, largest_percent_preferring_free_A=max(free_crossings),
                              strict_switch_scales=switches)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compiled_logs", nargs=3, type=Path)
    run(parser.parse_args().compiled_logs)
