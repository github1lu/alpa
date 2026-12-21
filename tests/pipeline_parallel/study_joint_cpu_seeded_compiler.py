"""Replay the seeded optimizer through real CPU Jaxpr preparation and emission."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from alpa import JointZeroBubbleCandidate, JointZeroBubbleStageOption
from alpa.pipeline_parallel import compile_executable as compiler, zb_joint
from alpa.pipeline_parallel.zero_bubble import schedule_tasks
from study_joint_cpu_cap_critical import graph, raw_data, scores
from study_joint_cpu_cap_switch_replay import CAPS, fits
from study_joint_cpu_exact_orders import make_fixture
from study_joint_cpu_fifo_search import exact_table
from test_joint_cpu_live_bytes import logical_bytes
from test_joint_cpu_numerical import compile_case, interpret


def compile_fixture(fixture, option, *, rejection=False):
    micro, full, size, donated, flags, *_ = fixture
    return compile_case(micro, full, size, donated, flags, option, 4,
                        expect_rejection=rejection)


def seconds(values):
    return tuple(value * 1e-9 for value in values)


def candidate(name, placement, pipeline, phases, lags, problem):
    tail = [0] * problem.depth
    for stage, mesh in pipeline.apply_grad_placement.items():
        tail[mesh] = phases[stage]
    return JointZeroBubbleCandidate(
        name, placement, tuple(map(seconds, problem.phases)), (1, 0),
        transfer_seconds=(seconds(lags),), update_seconds=seconds(tail))


class SearchMonitor:
    """Record native calls while executing the unmodified estimator and search."""

    def __init__(self):
        self.search = zb_joint.search
        self.estimate = compiler.singleton_logical_peaks
        self.reset()

    def reset(self):
        self.result = None
        self.estimates = 0
        self.estimator_ns = 0
        self.search_ns = 0

    def record_search(self, *args, **kwargs):
        start = perf_counter_ns()
        self.result = self.search(*args, **kwargs)
        self.search_ns = perf_counter_ns() - start
        return self.result

    def record_estimate(self, *args, **kwargs):
        start = perf_counter_ns()
        try:
            return self.estimate(*args, **kwargs)
        finally:
            self.estimates += 1
            self.estimator_ns += perf_counter_ns() - start


def check_controls(fixture, candidates):
    default, _ = compile_fixture(fixture, fixture[-1]["A"])
    schedule = default.schedule
    assert schedule.joint_order is None
    assert schedule.schedules == schedule_tasks(
        schedule.num_mesh, schedule.num_batch, schedule.dependency, schedule.apply_grad_placement)
    print(json.dumps(dict(control="default_greedy", rows=len(schedule.schedules))))

    for cap, budget, seeded, termination in (
            (CAPS[2], 64, False, "frontier_exhausted"),
            ((0, 0), 16, True, "score_budget")):
        option = JointZeroBubbleStageOption(candidates, budget, cap, estimate_singleton_memory=True,
                                           seed_low_memory_orders=seeded)
        try:
            compile_fixture(fixture, option, rejection=True)
        except zb_joint.NoFeasiblePair as exc:
            assert exc.termination == termination
            assert exc.over_cap == exc.scored == (16 if seeded else 54) and exc.unmodeled == 0
            print(json.dumps(dict(control=termination, cap=cap, scored=exc.scored,
                                  over_cap=exc.over_cap, unmodeled=exc.unmodeled)))
        else:
            raise AssertionError("Control admitted an ineligible order")

    try:
        compile_fixture(fixture, JointZeroBubbleStageOption(candidates, seed_low_memory_orders=True),
                        rejection=True)
    except ValueError as exc:
        assert str(exc) == "Low-memory order seeds require logical memory caps"
        print(json.dumps(dict(control="missing_cap", diagnostic=str(exc))))
    else:
        raise AssertionError("Seeded search accepted missing caps")


def check_compile(fixture, candidates, cap, budget, oracle, pools, monitor, verified):
    _, _, _, _, _, args, expected, _, placements = fixture
    monitor.reset()
    option = JointZeroBubbleStageOption(
        candidates, budget, cap, estimate_singleton_memory=True, seed_low_memory_orders=True)
    start = perf_counter_ns()
    config, stages = compile_fixture(fixture, option)
    compile_ns = perf_counter_ns() - start
    result = monitor.result
    assert result is not None and result.termination == "score_budget"
    assert monitor.estimates == len(result.scores) == budget
    assert all(pools[s.placement][s.order] == s.peaks for s in result.scores)
    winner = result.winner
    assert winner is not None and config.schedule.joint_order == winner.order
    assert (config.manual_stage_option.forward_stage_layer_ids ==
            placements[winner.placement].forward_stage_layer_ids)
    _, peaks = logical_bytes(config, args)
    assert tuple(peaks[i] for i in range(2)) == winner.peaks and fits(winner.peaks, cap)
    key = (winner.placement, winner.order)
    if key not in verified:
        actual, _ = interpret(config, stages, args)
        assert len(actual) == len(expected)
        for found, reference in zip(actual, expected):
            np.testing.assert_allclose(found, reference, rtol=2e-6, atol=2e-7)
        verified.add(key)

    found = dict.fromkeys(pools)
    for score in result.scores:
        if score.memory_status == "modeled_fit":
            duration = round(score.execution.time * 1e9)
            old = found[score.placement]
            found[score.placement] = duration if old is None else min(duration, old)
    duration = round(winner.execution.time * 1e9)
    best = min(time for time in oracle.values() if time is not None)
    if cap[0] == 5016:
        assert found == oracle
    if budget == 64 or cap[0] <= 5016:
        assert duration == best
    if cap[0] == 5015:
        assert found["B"] is None
    return dict(budget=budget, cap=cap, selected=winner.placement, order=winner.order,
                ns=duration, peaks=winner.peaks, by_cut=found, exact=oracle, regret=duration-best,
                scored=len(result.scores), invalid=result.invalid, estimates=monitor.estimates,
                estimator_ns=monitor.estimator_ns, search_ns=monitor.search_ns, compile_ns=compile_ns)


def run(pool_path, compiled_logs, *, witness_only=False):
    pools = exact_table(pool_path)
    fixture = make_fixture()
    pipelines, placements = fixture[-2:]
    monitor = SearchMonitor()
    verified = set()
    for process, log in enumerate(compiled_logs, 1):
        _, sample, copies, rows = raw_data(log)
        profiles = sorted({(r["round"], r["lag_policy"]) for r in rows},
                          key=lambda p: (p[0] if p[0] != "median" else 7, p[1]))
        for round_id, policy in profiles:
            witness = (process, round_id, policy) == (1, 4, "zero")
            if witness_only and not witness:
                continue

            def pick(values):
                return int(median(values)) if round_id == "median" else values[round_id]

            candidates, ranking = [], {}
            for name, pipeline in pipelines.items():
                phase = {i: pick(s) for (cut, i), s in sample.items() if name == cut}
                lag = (0, 0) if policy == "zero" else tuple(pick(s) for s in copies[name])
                problem = graph(name, pipeline, phase, lag)
                candidates.append(candidate(name, placements[name], pipeline, phase, lag, problem))
                ranking[name] = scores(problem, pools[name])
            candidates = tuple(candidates)
            if witness:
                check_controls(fixture, candidates)
            with patch.object(zb_joint, "search", monitor.record_search), patch.object(
                    compiler, "singleton_logical_peaks", monitor.record_estimate):
                for cap in CAPS:
                    oracle = {name: next((t for t, order in ranked
                                         if fits(pools[name][order], cap)), None)
                              for name, ranked in ranking.items()}
                    for budget in (16, 32, 64):
                        record = check_compile(fixture, candidates, cap, budget, oracle, pools,
                                               monitor, verified)
                        print(json.dumps(dict(process=process, round=round_id, lag=policy,
                                              **record)), flush=True)
    print(json.dumps(dict(numerical_orders=len(verified))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path)
    parser.add_argument("profiles", type=Path, nargs=3)
    parser.add_argument("--witness-only", action="store_true")
    args = parser.parse_args()
    run(args.pool, args.profiles, witness_only=args.witness_only)
