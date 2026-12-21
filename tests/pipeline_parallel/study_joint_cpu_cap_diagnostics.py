"""CPU regression for score ceilings, exhausted frontiers and unknown bytes."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

from jax import core, linear_util as lu
import jax.numpy as jnp
import numpy as np

from alpa import JointZeroBubbleCandidate, JointZeroBubbleStageOption, ManualLayerOption, ManualStageOption
from alpa.pipeline_parallel.zb_joint import NoFeasiblePair
from alpa.util import GradFuncTransformContext, trace_jaxpr_with_micro_batch
from study_joint_cpu_cap_holdout import FIXTURES, momentum_step
from study_joint_cpu_compiler_holdout import read_holdout
from test_joint_cpu_live_bytes import logical_bytes
from test_joint_cpu_numerical import compile_case, interpret


def run(path):
    tables, _ = read_holdout(path)
    widths, batches = FIXTURES[0]
    weights = tuple(zip(widths, widths[1:]))
    n = len(weights)
    shapes = weights * 2 + ((7 * batches, widths[0]),)
    avals = tuple(core.ShapedArray(s, jnp.float32) for s in shapes)
    batch = (False,) * (2 * n) + (True,)
    donated = (True,) * (2 * n) + (False,)
    with GradFuncTransformContext(ManualLayerOption().transform):
        micro, size = trace_jaxpr_with_micro_batch(lu.wrap_init(momentum_step), batch, batches, avals)
        full, _ = trace_jaxpr_with_micro_batch(lu.wrap_init(momentum_step), batch, 1, avals)
    candidates = []
    for cut in range(1, n):
        name = str(cut)
        placement = ManualStageOption([list(range(cut)), list(range(cut, n))],
                                      [(1, 1)] * 2, [(1, 1)] * 2, [{}, {}])
        phases = ((cut + 2, 0, cut + 1), (n - cut + 1, n - cut + 1, 2 * (n - cut) + 1))
        candidates.append(JointZeroBubbleCandidate(
            name, placement, phases, (1, 0), update_seconds=(1, 1),
            logical_memory_peaks=tables[0, name]))
    caps = (1632, 1348)
    original = JointZeroBubbleStageOption(tuple(candidates), 18, caps)
    config, stages = compile_case(micro, full, size, donated, batch, original, batches)
    rng = np.random.default_rng(2081)
    args = tuple(jnp.asarray(rng.normal(0, .2, s), dtype=jnp.float32) for s in shapes)
    _, peaks = logical_bytes(config, args)
    assert tuple(peaks.values()) == caps
    actual, _ = interpret(config, stages, args)
    reference = momentum_step(*args)
    assert len(actual) == len(reference)
    for result, expected in zip(actual, reference):
        np.testing.assert_allclose(result, expected, rtol=2e-6, atol=2e-7)
    print(json.dumps(dict(caps=caps, budget=18, accepted=True, peaks=peaks)), flush=True)

    no_witness = tuple(replace(candidate, logical_memory_peaks={
        order: peak for order, peak in candidate.logical_memory_peaks.items()
        if not all(peak[m] <= caps[m] for m in range(2))}) for candidate in candidates)
    smaller = caps[0], caps[1] - 1
    cases = (
        ("fit_beyond_budget", replace(original, evaluation_budget=16),
         ("score_budget", 16, 16, 0)),
        ("strict_exact_budget", replace(original, logical_memory_caps=smaller),
         ("score_budget", 18, 18, 0)),
        ("strict_frontier", replace(original, logical_memory_caps=smaller, evaluation_budget=19),
         ("frontier_exhausted", 18, 18, 0)),
        ("unknown_witness", replace(original, candidates=no_witness, evaluation_budget=19),
         ("frontier_exhausted", 18, 17, 1)),
        ("legacy_screen", replace(original, candidates=tuple(
            replace(c, max_n_succ_stages=(-1, 0)) for c in candidates)),
         ("legacy_screen", 0, 0, 0)),
    )
    for name, spec, expected in cases:
        try:
            compile_case(micro, full, size, donated, batch, spec, batches, expect_rejection=True)
        except NoFeasiblePair as exc:
            actual = exc.termination, exc.scored, exc.over_cap, exc.unmodeled
            assert actual == expected, (name, actual, expected)
            print(json.dumps(dict(case=name, caps=spec.logical_memory_caps,
                                  budget=spec.evaluation_budget, diagnostic=actual)), flush=True)
        else:
            raise AssertionError(f"{name} should have been rejected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("holdout_log", type=Path)
    run(parser.parse_args().holdout_log)
