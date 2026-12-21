"""Compiler and budget controls for a training-selected CPU timing witness."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from alpa import JointZeroBubbleCandidate, JointZeroBubbleStageOption
from alpa.pipeline_parallel.zb_joint import NoFeasiblePair, evaluate
from study_joint_cpu_both_cuts_fit import PHASES, fixture, load_tables
from study_joint_cpu_branched_cut_switch import update
from study_joint_cpu_cap_holdout import model
from test_joint_cpu_live_bytes import logical_bytes
from test_joint_cpu_numerical import compile_case, interpret


def run(path):
    tables = load_tables(path)
    shapes, batch, donate, micro, full, size, placements, prepared = fixture()
    rng = np.random.default_rng(31301)
    args = tuple(jnp.asarray(rng.normal(0, .2, s), dtype=jnp.float32) for s in shapes)
    reference = update(*args)
    delay = (5, 5)
    profiles = dict(A=PHASES[33], B=PHASES[58])
    problems = {name: model(name, p, 4, profiles[name], delay) for name, p in prepared.items()}
    ranked = sorted((evaluate(problems[name], order).time, name, order)
                    for name, table in tables.items() for order in table)
    candidates = tuple(JointZeroBubbleCandidate(
        n, p, profiles[n], (1, 0), transfer_seconds=(delay,), update_seconds=(1, 1),
        logical_memory_peaks=tables[n]) for n, p in placements.items())
    by_mode = {"table": candidates,
               "lazy": tuple(replace(c, logical_memory_peaks=None) for c in candidates)}
    cut_by_layers = {tuple(map(tuple, p.forward_stage_layer_ids)): n for n, p in placements.items()}

    def check(config, stages):
        order = config.schedule.joint_order
        cut = cut_by_layers[tuple(map(tuple, config.manual_stage_option.forward_stage_layer_ids))]
        _, peaks = logical_bytes(config, args)
        assert tuple(peaks[i] for i in range(2)) == tables[cut][order]
        actual, _ = interpret(config, stages, args)
        assert len(actual) == len(reference)
        for got, expected in zip(actual, reference):
            np.testing.assert_allclose(got, expected, rtol=2e-6, atol=2e-7)
        return evaluate(problems[cut], order).time, cut, order

    uncapped = JointZeroBubbleStageOption(candidates, 64)
    selected = check(*compile_case(micro, full, size, donate, batch, uncapped, 4))
    assert selected == ranked[0] and selected[1] == "A"
    print(json.dumps(dict(uncapped=selected[:2])), flush=True)
    for cap1 in (655, 2647, 2648, 2840):
        caps = (5432, cap1)
        eligible = [r for r in ranked if all(v <= c for v, c in zip(tables[r[1]][r[2]], caps))]
        optimum = eligible[0] if eligible else None
        if cap1 in (2648, 2840):
            assert {r[1] for r in eligible} == {"A", "B"} and optimum[1] == "B"
        elif cap1 == 655:
            assert optimum is None
        for budget in (2, 8, 27, 54, 55):
            choices = {}
            for mode, supplied in by_mode.items():
                option = JointZeroBubbleStageOption(supplied, budget, caps,
                                                    estimate_singleton_memory=mode == "lazy")
                try:
                    config, stages = compile_case(micro, full, size, donate, batch, option, 4,
                                                  expect_rejection=optimum is None)
                except NoFeasiblePair as exc:
                    reason = exc.termination, exc.scored, exc.over_cap, exc.unmodeled
                    assert exc.unmodeled == 0
                    assert budget < 54 or optimum is None
                    if optimum is None:
                        assert reason == ("score_budget" if budget <= 54 else "frontier_exhausted",
                                          min(budget, 54), min(budget, 54), 0)
                    choices[mode] = dict(rejected=reason)
                else:
                    result = check(config, stages)
                    peak = tables[result[1]][result[2]]
                    assert all(v <= c for v, c in zip(peak, caps))
                    assert budget < 54 or result == optimum
                    choices[mode] = dict(time=result[0], cut=result[1], order=result[2], peak=peak)
            assert choices["table"] == choices["lazy"]
            print(json.dumps(dict(caps=caps, budget=budget, oracle=optimum[:2] if optimum else None,
                                  counts={n: sum(r[1] == n for r in eligible) for n in placements},
                                  outcome=choices["lazy"])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("switch_log", type=Path)
    run(parser.parse_args().switch_log)
