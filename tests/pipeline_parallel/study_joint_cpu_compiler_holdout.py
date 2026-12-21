"""Pass frozen held-out CPU byte profiles through actual compiler admission."""
import argparse
import json
from pathlib import Path

from jax import core, linear_util as lu
import jax.numpy as jnp
import numpy as np

from alpa import (AutoShardingOption, JointZeroBubbleCandidate,
                  JointZeroBubbleStageOption, ManualLayerOption, ManualStageOption)
from alpa.device_mesh import VirtualPhysicalMesh
from alpa.pipeline_parallel import compile_executable as compiler
from alpa.pipeline_parallel.zb_joint import NoFeasiblePair, evaluate
from alpa.util import GradFuncTransformContext, trace_jaxpr_with_micro_batch
from study_joint_cpu_cap_holdout import FIXTURES, model, momentum_step
from test_joint_cpu_live_bytes import logical_bytes
from test_joint_cpu_numerical import compile_case, interpret


WITNESSES = ((0, 1, (0, 0), (1632, 1348), 16),
             (1, 1, (0, 0), (1384, 1484), 32),
             (2, 2, (0, 0), (2760, 1480), 16))


def read_holdout(path):
    tables = {}
    controls = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if "order" in row:
            table = tables.setdefault((row["fixture"], row["cut"]), {})
            order = tuple(tuple(tuple(task) for task in mesh) for mesh in row["order"])
            table[order] = tuple(row["peaks"][str(i)] for i in range(2))
        if "budget" in row:
            controls[row["fixture"], row["bias"], tuple(row["delay"]),
                     tuple(row["caps"]), row["budget"]] = row
    return tables, controls


def run(path):
    tables, controls = read_holdout(path)
    recoveries = 0
    for fixture, bias, delays, caps, low in WITNESSES:
        widths, batches = FIXTURES[fixture]
        weights = tuple(zip(widths, widths[1:]))
        n = len(weights)
        shapes = weights * 2 + ((7 * batches, widths[0]),)
        avals = tuple(core.ShapedArray(s, jnp.float32) for s in shapes)
        donated = (True,) * (2 * n) + (False,)
        batch = (False,) * (2 * n) + (True,)
        rng = np.random.default_rng(19301 + fixture)
        args = tuple(jnp.asarray(rng.normal(0, .2, s), dtype=jnp.float32) for s in shapes)
        expected = momentum_step(*args)
        with GradFuncTransformContext(ManualLayerOption().transform):
            micro, size = trace_jaxpr_with_micro_batch(lu.wrap_init(momentum_step), batch, batches, avals)
            full, _ = trace_jaxpr_with_micro_batch(lu.wrap_init(momentum_step), batch, 1, avals)
        candidates, graphs = [], {}
        for cut in range(1, n):
            name = str(cut)
            placement = ManualStageOption([list(range(cut)), list(range(cut, n))],
                                          [(1, 1)] * 2, [(1, 1)] * 2, [{}, {}])
            phases = ((bias * (cut + 2), 0, cut + 1),
                      (n - cut + 1, bias + n - cut, 2 * (n - cut) + 1))
            candidates.append(JointZeroBubbleCandidate(
                name, placement, phases, (1, 0), transfer_seconds=(delays,),
                update_seconds=(1, 1), logical_memory_peaks=tables[fixture, name]))
            mesh = VirtualPhysicalMesh([0], [{"NodeManagerAddress": "127.0.0.1"}], 2)
            pipeline = compiler._prepare_pipeline(
                micro, full, size, donated, mesh, batches, "zero_bubble",
                AutoShardingOption(), placement, joint_graph=True)
            graphs[name] = model(name, pipeline, batches, phases, delays)
        oracle = min((evaluate(graphs[c.placement_id], order).time, c.placement_id, order)
                     for c in candidates for order, peaks in c.logical_memory_peaks.items()
                     if all(peak <= cap for peak, cap in zip(peaks, caps)))
        high = sum(len(c.logical_memory_peaks) for c in candidates)
        control = controls[fixture, bias, delays, caps, low]
        assert control["oracle"] == list(oracle[:2])
        expected_low = control["joint"]["candidate"]
        for budget in (low, max(high, low + 1)):
            option = JointZeroBubbleStageOption(tuple(candidates), budget, caps)
            should_miss = budget == low and expected_low is None
            try:
                config, stages = compile_case(
                    micro, full, size, donated, batch, option, batches,
                    expect_rejection=should_miss)
            except NoFeasiblePair as error:
                assert should_miss
                recoveries += 1
                print(json.dumps(dict(fixture=fixture, budget=budget, caps=caps,
                                      miss=str(error), known_oracle=oracle[:2])), flush=True)
                continue
            assert not should_miss
            cut = str(len(config.manual_stage_option.forward_stage_layer_ids[0]))
            order = config.schedule.joint_order
            estimate = evaluate(graphs[cut], order).time
            if budget == low:
                assert cut == expected_low and estimate == oracle[0] + control["joint"]["gap"]
            else:
                assert (estimate, cut, order) == oracle
            _, emitted_bytes = logical_bytes(config, args)
            assert tuple(emitted_bytes[m] for m in range(2)) == tables[fixture, cut][order]
            assert all(peak <= caps[m] for m, peak in emitted_bytes.items())
            actual, _ = interpret(config, stages, args)
            assert len(actual) == len(expected)
            for result, reference in zip(actual, expected):
                np.testing.assert_allclose(result, reference, atol=2e-7, rtol=2e-6)
            print(json.dumps(dict(fixture=fixture, budget=budget, caps=caps, winner=cut,
                                  estimate=estimate, peaks=emitted_bytes, order=order)), flush=True)
    assert recoveries >= 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("holdout_log", type=Path)
    run(parser.parse_args().holdout_log)
