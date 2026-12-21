"""Compare compiler-derived capped decisions against the branched emitter oracle."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

from jax import core, linear_util as lu
import jax.numpy as jnp
import numpy as np

from alpa import (AutoShardingOption, JointZeroBubbleCandidate,
                  JointZeroBubbleStageOption, ManualLayerOption, ManualStageOption)
from alpa.device_mesh import VirtualPhysicalMesh
from alpa.pipeline_parallel import compile_executable as compiler
from alpa.pipeline_parallel.zb_joint import NoFeasiblePair, evaluate, search
from alpa.util import GradFuncTransformContext, trace_jaxpr_with_micro_batch
from study_joint_cpu_branched_memory import branched_step
from study_joint_cpu_cap_holdout import model
from study_joint_cpu_cap_timing import PROFILES
from test_joint_cpu_live_bytes import logical_bytes
from test_joint_cpu_numerical import compile_case, interpret


def run(log):
    mask = (True, False, True, False, True, False, False)
    recorded = {}
    for line in log.read_text().splitlines():
        row = json.loads(line)
        if "index" in row and tuple(row["mask"]) == mask:
            recorded[row["case"], row["index"]] = tuple(row["emitted"][str(i)] for i in range(2))

    for case, (width_in, hidden, out, length, cap1) in enumerate(
            ((5, 4, 3, 16, 640), (3, 7, 2, 28, 1232))):
        shapes = ((width_in, hidden), (hidden, out), (hidden, out)) * 2 + ((length, width_in),)
        avals = tuple(core.ShapedArray(s, jnp.float32) for s in shapes)
        rng = np.random.default_rng(26318 + case)
        args = tuple(jnp.asarray(rng.normal(0, .2, s), dtype=jnp.float32) for s in shapes)
        reference = branched_step(*args)
        batch = (False,) * 6 + (True,)
        placement = ManualStageOption([[0], [1]], [(1, 1)] * 2, [(1, 1)] * 2, [{}, {}])
        with GradFuncTransformContext(ManualLayerOption().transform):
            micro, size = trace_jaxpr_with_micro_batch(lu.wrap_init(branched_step), batch, 4, avals)
            full, _ = trace_jaxpr_with_micro_batch(lu.wrap_init(branched_step), batch, 1, avals)
        mesh = VirtualPhysicalMesh([0], [{"NodeManagerAddress": "127.0.0.1"}], 2)
        pipeline = compiler._prepare_pipeline(
            micro, full, size, mask, mesh, 4, "zero_bubble", AutoShardingOption(),
            placement, joint_graph=True)
        graph = model("branch", pipeline, 4, PROFILES[0], (0, 0))
        frontier = search({"branch": graph}, {"branch": ()}, ("branch",), budget=64)
        assert frontier.termination == "frontier_exhausted"
        table = {s.order: recorded[case, i] for i, s in enumerate(frontier.scores)}
        cap = max(peak[0] for peak in table.values()), cap1

        def fits(order):
            return all(a <= b for a, b in zip(table[order], cap))

        for phases in PROFILES:
            graph = model("branch", pipeline, 4, phases, (0, 0))
            ranked = sorted((evaluate(graph, order).time, order) for order in table)
            feasible = [r for r in ranked if fits(r[1])]
            if feasible and not fits(ranked[0][1]):
                break
        else:
            print(json.dumps(dict(case=case, status="no_cap_switch")), flush=True)
            continue

        candidate = JointZeroBubbleCandidate("branch", placement, phases, (1, 0),
                                             update_seconds=(1, 1), logical_memory_peaks=table)
        baseline = JointZeroBubbleStageOption((candidate,))

        def verify(config, stages, order):
            assert config.schedule.joint_order == order
            _, observed = logical_bytes(config, args)
            assert tuple(observed[i] for i in range(2)) == table[order]
            actual, _ = interpret(config, stages, args)
            assert len(actual) == len(reference)
            for got, expected in zip(actual, reference):
                np.testing.assert_allclose(got, expected, rtol=2e-6, atol=2e-7)

        config, stages = compile_case(micro, full, size, mask, batch, baseline, 4)
        verify(config, stages, ranked[0][1])
        print(json.dumps(dict(case=case, uncapped_time=ranked[0][0],
                              uncapped_peaks=table[ranked[0][1]], caps=cap)))
        for lazy in (False, True):
            source = replace(candidate, logical_memory_peaks=None) if lazy else candidate
            for budget in (1, 64):
                option = JointZeroBubbleStageOption((source,), budget, cap, lazy)
                should_miss = budget == 1 and not fits(graph.existing_order)
                try:
                    config, stages = compile_case(micro, full, size, mask, batch, option, 4,
                                                  expect_rejection=should_miss)
                except NoFeasiblePair as exc:
                    assert should_miss and exc.termination == "score_budget"
                    print(json.dumps(dict(case=case, lazy=lazy, budget=budget,
                                          scored=exc.scored, over_cap=exc.over_cap)))
                    continue
                assert not should_miss
                order = graph.existing_order if budget == 1 else feasible[0][1]
                verify(config, stages, order)
                print(json.dumps(dict(case=case, lazy=lazy, budget=budget, peaks=table[order],
                                      time=evaluate(graph, order).time)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("branched_log", type=Path)
    run(parser.parse_args().branched_log)
