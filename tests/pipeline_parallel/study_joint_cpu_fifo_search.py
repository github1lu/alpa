"""Matched-score CPU study of FIFO-preserving adjacent swaps."""
import argparse
from dataclasses import replace
from itertools import chain
import json
from math import inf
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

from alpa.pipeline_parallel import zb_joint
from study_joint_cpu_cap_critical import graph, raw_data, scores
from study_joint_cpu_cap_switch_replay import CAPS, emit, fits
from study_joint_cpu_exact_orders import make_fixture


W_MOVES = zb_joint.w_moves


def adjacent_non_w(order):
    for mesh, tasks in enumerate(order):
        for index, (left, right) in enumerate(zip(tasks, tasks[1:])):
            if left[1] != right[1] and "W" not in (left[1], right[1]):
                swapped = tasks[:index] + (right, left) + tasks[index + 2:]
                yield order[:mesh] + (swapped,) + order[mesh + 1:]


def expanded_moves(order):
    return chain(adjacent_non_w(order), W_MOVES(order))


def exact_table(path):
    result = {"A": {}, "B": {}}
    for line in path.read_text().splitlines():
        if line.startswith("{"):
            row = json.loads(line)
            if "order" in row:
                order = tuple(tuple(map(tuple, part)) for part in row["order"])
                result[row["cut"]][order] = tuple(row["peaks"])
    assert all(len(p) == 422 for p in result.values())
    return result


def backward_first(problem):
    """Construct one FIFO schedule by draining a batch at a time."""
    phase_priority = {"W": 0, "BW": 0, "B": 1, "F": 2}
    remaining = {task for task in problem.parents if task[1] != "U"}
    done = set()
    credit = [0] * problem.depth
    queues = [[] for _ in credit]
    while remaining:
        ready = [task for task in remaining if problem.parents[task].keys() <= done and
                 (task[1] != "F" or credit[task[0]] == 0)]
        if not ready:
            raise ValueError("Graph cannot run with one forward credit per mesh")
        mesh, phase, batch = min(ready, key=lambda task: (phase_priority[task[1]],
                                                        task[2], task[0], task[1]))
        task = mesh, phase, batch
        credit[mesh] += {"F": 1, "B": 0, "W": -1, "BW": -1}[phase]
        queues[mesh].append(task)
        done.add(task)
        remaining.remove(task)
    return tuple(tuple(queue) for queue in queues)


def compare(graphs, tables, moves, cap, oracle, *, quota=0, over_cap_key=None,
            reserve=False, additional_orders=None):
    problems = {name: replace(g, memory=zb_joint.logical_memory_admission(
        cap, tables[name], g.depth)) for name, g in graphs.items()}
    adjacency = dict.fromkeys(graphs, ())
    with patch.object(zb_joint, "w_moves", moves):
        for budget in (16, 32, 64):
            start = perf_counter_ns()
            result = zb_joint.search(problems, adjacency, tuple(sorted(graphs)),
                                     budget=budget, change_placement=False,
                                     placement_quota=quota, over_cap_key=over_cap_key,
                                     reserve_missing_until=budget * 3 // 4 if reserve else 0,
                                     additional_orders=additional_orders)
            elapsed = perf_counter_ns() - start
            assert len(result.scores) <= budget
            assert all(tables[s.placement][s.order] == s.peaks for s in result.scores)
            fits_by_cut = {name: [] for name in graphs}
            scored_by_cut = dict.fromkeys(graphs, 0)
            first_fit = dict.fromkeys(graphs)
            for number, score in enumerate(result.scores, 1):
                name = score.placement
                scored_by_cut[name] += 1
                if score.memory_status == "modeled_fit":
                    fits_by_cut[name].append(score.execution.time)
                    if first_fit[name] is None:
                        first_fit[name] = dict(global_index=number, cut_index=scored_by_cut[name])
            winner = result.winner
            outcome = None
            if winner:
                regret = winner.execution.time - oracle[0]
                assert regret >= 0 and fits(winner.peaks, cap)
                assert cap[0] != 5015 or winner.placement != "B"
                outcome = dict(cut=winner.placement, time=winner.execution.time, peak=winner.peaks,
                               regret=regret, order=winner.order)
            yield dict(budget=budget, outcome=outcome, scored=len(result.scores),
                       invalid=result.invalid, termination=result.termination, elapsed_ns=elapsed,
                       fits={n: len(v) for n, v in fits_by_cut.items()},
                       first_fit=first_fit, scored_by_cut=scored_by_cut,
                       best_by_cut={n: min(v) if v else None for n, v in fits_by_cut.items()})


def policies(archived, pools, cap, queue_ablation):
    if not queue_ablation:
        yield "w_only", W_MOVES, archived, 0, None
        yield "adjacent_and_w", expanded_moves, pools, 0, None
        return

    def excess(score):
        if score.peaks is None:
            return inf
        return sum(max(peak - limit, 0) for peak, limit in zip(score.peaks, cap))

    yield "time_global", expanded_moves, pools, 0, None
    yield "time_quota", expanded_moves, pools, 8, None
    yield "deficit_global", expanded_moves, pools, 0, excess
    yield "deficit_quota", expanded_moves, pools, 8, excess


def run(pool_path, compiled_logs, queue_ablation=False, reserve_study=False):
    pools = exact_table(pool_path)
    fixture = make_fixture()
    pipelines = fixture[-2]
    verified = set()
    for process, log in enumerate(compiled_logs, 1):
        archived, samples, copies, observed = raw_data(log)
        profiles = sorted({(r["round"], r["lag_policy"]) for r in observed},
                          key=lambda p: (p[0] if p[0] != "median" else 7, p[1]))
        for round_id, policy in profiles:
            def pick(seq):
                return int(median(seq)) if round_id == "median" else seq[round_id]

            graphs = {}
            for name, pipeline in pipelines.items():
                phases = {i: pick(s) for (n, i), s in samples.items() if n == name}
                lag = (0, 0) if policy == "zero" else tuple(pick(s) for s in copies[name])
                graphs[name] = graph(name, pipeline, phases, lag)
            ranked = sorted((time, name, order) for name, g in graphs.items()
                            for time, order in scores(g, pools[name]))
            extra = {name: backward_first(g) for name, g in graphs.items()} if reserve_study else {}
            for name, order in extra.items():
                assert order in pools[name]
            if reserve_study:
                print(json.dumps(dict(process=process, round=round_id, lag=policy,
                                      seed_peaks={n: pools[n][o] for n, o in extra.items()})))
            for cap in CAPS:
                oracle = next(row for row in ranked if fits(pools[row[1]][row[2]], cap))
                configured = list(policies(archived, pools, cap, queue_ablation))
                if reserve_study:
                    baseline = configured[-1]
                    configured = [baseline, ("missing_cut", *baseline[1:]),
                                  ("low_credit_seed", *baseline[1:])]
                for method, moves, tables, quota, key in configured:
                    for row in compare(
                            graphs, tables, moves, cap, oracle, quota=quota, over_cap_key=key,
                            reserve=method == "missing_cut",
                            additional_orders=extra if method == "low_credit_seed" else None):
                        print(json.dumps(dict(process=process, round=round_id, lag=policy, cap=cap,
                                              method=method, exact_time=oracle[0],
                                              exact_cut=oracle[1], **row)), flush=True)
                        outcome = row["outcome"]
                        witness = (process, round_id, policy, row["budget"]) == (1, 4, "zero", 64)
                        check = (cap[0] == 5016 if queue_ablation else method == "adjacent_and_w")
                        if not witness or not check or not outcome:
                            continue
                        key = outcome["cut"], outcome["order"]
                        if key not in verified:
                            emit(*key, outcome["peak"], fixture)
                            verified.add(key)
    print(json.dumps(dict(verified_orders=len(verified))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exact_pool", type=Path)
    parser.add_argument("compiled_logs", type=Path, nargs=3)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--queue-ablation", action="store_true")
    mode.add_argument("--reserve-study", action="store_true")
    args = parser.parse_args()
    run(args.exact_pool, args.compiled_logs, args.queue_ablation or args.reserve_study,
        args.reserve_study)
