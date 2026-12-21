"""Emit a retrospectively selected cap switch on archived CPU timing inputs."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import median

import numpy as np

from alpa import JointZeroBubbleCandidate, JointZeroBubbleStageOption
from alpa.pipeline_parallel.zb_joint import NoFeasiblePair
from study_joint_cpu_cap_critical import graph, raw_data, scores
from study_joint_cpu_exact_orders import make_fixture
from test_joint_cpu_live_bytes import logical_bytes
from test_joint_cpu_numerical import compile_case, interpret


CAPS = ((7416, 3712), (7416, 3968), (5016, 3712), (5016, 5016), (5015, 5016))


def fits(peak, cap):
    return all(value <= limit for value, limit in zip(peak, cap))


def emit(name, order, peak, fixture):
    micro, full, size, donated, flags, args, expected, _, placements = fixture
    cfg, stages = compile_case(micro, full, size, donated, flags, replace(
        placements[name], zero_bubble_order=order), 4)
    assert cfg.schedule.joint_order == order
    _, observed_peaks = logical_bytes(cfg, args)
    assert tuple(observed_peaks[i] for i in range(2)) == peak
    actual, _ = interpret(cfg, stages, args)
    assert len(actual) == len(expected)
    for found, target in zip(actual, expected):
        np.testing.assert_allclose(found, target, rtol=2e-6, atol=2e-7)
    print(json.dumps(dict(emitted=name, order=order, peaks=peak, numerical=True)))


def check_compiler(candidates, fixture):
    micro, full, size, donated, flags, *_ = fixture
    option = JointZeroBubbleStageOption(tuple(candidates), 64, CAPS[2],
                                        estimate_singleton_memory=True)
    try:
        compile_case(micro, full, size, donated, flags, option, 4, expect_rejection=True)
    except NoFeasiblePair as exc:
        assert exc.termination == "frontier_exhausted" and exc.scored == exc.over_cap == 54
        assert exc.unmodeled == 0
        print(json.dumps(dict(stock_termination=exc.termination, scored=exc.scored,
                              over_cap=exc.over_cap, unmodeled=exc.unmodeled)))
    else:
        raise AssertionError("W-only pool unexpectedly admitted a pair")


def run(pool_path, compiled_logs):
    pools = {"A": {}, "B": {}}
    for line in pool_path.read_text().splitlines():
        if line.startswith("{"):
            row = json.loads(line)
            if "order" in row:
                pools[row["cut"]][tuple(tuple(map(tuple, seq)) for seq in row["order"])] = tuple(row["peaks"])
    assert all(len(p) == 422 for p in pools.values())
    fixture = make_fixture()
    pipelines, placements = fixture[-2:]
    verified = set()
    for process, log in enumerate(compiled_logs, 1):
        archived, samples, copies, observed = raw_data(log)
        profiles = sorted({(r["round"], r["lag_policy"]) for r in observed},
                          key=lambda p: (p[0] if p[0] != "median" else 7, p[1]))
        for round_id, policy in profiles:
            def pick(values):
                return int(median(values)) if round_id == "median" else values[round_id]

            rankings, free, candidates = {}, {}, []
            for name, pipeline in pipelines.items():
                phases = {index: pick(s) for (cut, index), s in samples.items() if name == cut}
                lag = (0, 0) if policy == "zero" else tuple(pick(s) for s in copies[name])
                problem = graph(name, pipeline, phases, lag)
                rankings[name] = scores(problem, pools[name])
                free[name] = rankings[name][0]
                tails = [0, 0]
                for stage, mesh in pipeline.apply_grad_placement.items():
                    tails[mesh] = phases[stage] * 1e-9
                candidates.append(JointZeroBubbleCandidate(
                    name, placements[name], tuple(tuple(v * 1e-9 for v in row)
                                                 for row in problem.phases),
                    (1, 0), transfer_seconds=(tuple(v * 1e-9 for v in lag),),
                    update_seconds=tuple(tails)))
            for cap in CAPS:
                best, reachable = {}, {}
                for name, ranking in rankings.items():
                    best[name] = next((item for item in ranking if fits(pools[name][item[1]], cap)), None)
                    reachable[name] = sum(fits(peak, cap) for peak in archived[name].values())
                free_times = {n: item[0] for n, item in free.items()}
                capped_times = {n: item[0] if item else None for n, item in best.items()}
                strict = (all(best.values()) and
                          (free_times["A"] - free_times["B"]) *
                          (capped_times["A"] - capped_times["B"]) < 0)
                print(json.dumps(dict(process=process, round=round_id, policy=policy,
                                      cap=cap, free=free_times, capped=capped_times,
                                      strict=strict, w_feasible=reachable)))
                if (process, round_id, policy) != (1, 4, "zero"):
                    continue
                if cap == CAPS[2]:
                    assert free_times == {"A": 70512, "B": 57747}
                    assert capped_times == {"A": 72770, "B": 77711} and strict
                    assert reachable == {"A": 0, "B": 0}
                    check_compiler(candidates, fixture)
                for selection in (free, best):
                    for name, item in selection.items():
                        if item and (name, item[1]) not in verified:
                            emit(name, item[1], pools[name][item[1]], fixture)
                            verified.add((name, item[1]))
    print(json.dumps(dict(verified_orders=len(verified))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exact_pool", type=Path)
    parser.add_argument("compiled_logs", nargs=3, type=Path)
    args = parser.parse_args()
    run(args.exact_pool, args.compiled_logs)
