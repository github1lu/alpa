"""Exercise the opt-in compiler cap against frozen emitted CPU memory metadata."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from alpa import JointZeroBubbleCandidate, JointZeroBubbleStageOption
from alpa.pipeline_parallel.zb_joint import NoFeasiblePair
from study_joint_cpu_cap_timing import emitter_fixture, load_orders, PROFILES
from test_joint_cpu_live_bytes import logical_bytes
from test_joint_cpu_numerical import compile_case, interpret
from test_joint_cpu_optimizer_state import momentum_step


def run(path):
    peaks = load_orders(path)
    micro, full, size, donation, batch, shapes, cuts, _ = emitter_fixture()
    candidates = tuple(JointZeroBubbleCandidate(
        name, cuts[name], PROFILES[index], (1, 0), update_seconds=(1, 1),
        logical_memory_peaks={order: (v[0], v[1]) for order, v in peaks[name].items()})
                       for name, index in (("A", 0), ("B", 2)))

    def compile_with(spec, *, expect_rejection=False):
        return compile_case(micro, full, size, donation, batch, spec, 4,
                            expect_rejection=expect_rejection)

    args = tuple(jnp.asarray(np.random.default_rng(1891 + i).normal(0, .2, shape),
                             dtype=jnp.float32) for i, shape in enumerate(shapes))
    expected = momentum_step(*args)
    uncapped = JointZeroBubbleStageOption(candidates)
    capped = replace(uncapped, logical_memory_caps=(6720, 1800))
    for option, winner, expected_peak in (
            (uncapped, "A", {0: 3600, 1: 4968}),
            (capped, "B", {0: 6720, 1: 1464})):
        config, stages = compile_with(option)
        assert config.manual_stage_option.forward_stage_layer_ids == cuts[winner].forward_stage_layer_ids
        schedule = config.schedule.joint_order
        _, actual_peak = logical_bytes(config, args)
        assert actual_peak == expected_peak == peaks[winner][schedule]
        outputs, _ = interpret(config, stages, args)
        assert len(outputs) == len(expected)
        for result, reference in zip(outputs, expected):
            np.testing.assert_allclose(result, reference, rtol=2e-6, atol=2e-7)
        print(json.dumps(dict(caps=option.logical_memory_caps, winner=winner, peaks=actual_peak,
                              order=schedule)), flush=True)

    for spec, caught, match in (
            (replace(capped, logical_memory_caps=(3600, 1800)), NoFeasiblePair, "54 over cap"),
            (replace(capped, evaluation_budget=2), NoFeasiblePair, "2 scored, 2 over cap"),
            (replace(capped, candidates=tuple(replace(c, logical_memory_peaks={}) for c in candidates)),
             NoFeasiblePair, "54 unmodeled"),
            (replace(capped, candidates=(replace(candidates[0], logical_memory_peaks=None),
                                         candidates[1])), ValueError, "require a peak table")):
        try:
            compile_with(spec, expect_rejection=True)
        except caught as error:
            assert match in str(error)
            print(json.dumps(dict(caps=spec.logical_memory_caps, budget=spec.evaluation_budget,
                                  rejected=str(error))), flush=True)
        else:
            raise AssertionError(f"Expected {caught.__name__}")

    b = candidates[1]
    b_order = next(o for o in b.logical_memory_peaks if b.logical_memory_peaks[o] == (6720, 1464))
    partial = replace(capped, candidates=(replace(candidates[0], logical_memory_peaks={}),
                                        replace(b, logical_memory_peaks={b_order: (6720, 1464)})))
    config, _ = compile_with(partial)
    assert config.schedule.joint_order == b_order
    assert config.manual_stage_option.forward_stage_layer_ids == cuts["B"].forward_stage_layer_ids
    print(json.dumps(dict(partial_model="known supported order B selected", order=b_order)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("order_log", type=Path)
    run(parser.parse_args().order_log)
