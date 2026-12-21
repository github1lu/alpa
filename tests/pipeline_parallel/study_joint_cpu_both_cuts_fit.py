"""Freeze emitter footprints while looking for strict competitive cut reversals."""
import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path

from jax import core, linear_util as lu
import jax.numpy as jnp
import numpy as np

from alpa import (AutoShardingOption, JointZeroBubbleCandidate, JointZeroBubbleStageOption,
                  ManualLayerOption, ManualStageOption)
from alpa.device_mesh import VirtualPhysicalMesh
from alpa.pipeline_parallel import compile_executable as compiler
from alpa.pipeline_parallel.zb_joint import evaluate
from alpa.util import GradFuncTransformContext, trace_jaxpr_with_micro_batch
from study_joint_cpu_branched_cut_switch import update
from study_joint_cpu_cap_holdout import model
from test_joint_cpu_live_bytes import logical_bytes
from test_joint_cpu_numerical import compile_case, interpret


PHASES = tuple(((f0, 0, bw0), (f1, b1, w1))
               for f0, bw0, f1, b1, w1 in product((3, 5, 8, 12), (1, 4),
                                                 (1, 2, 4), (1, 3), (4, 7, 10)))
DELAYS = ((0, 0), (1, 3), (3, 1), (5, 5))


def load_tables(log):
    tables = {"A": {}, "B": {}}
    for line in log.read_text().splitlines():
        if line.startswith("{"):
            row = json.loads(line)
            if "cut" in row:
                order = tuple(tuple(tuple(task) for task in mesh) for mesh in row["order"])
                tables[row["cut"]][order] = tuple(row["peaks"])
    assert {k: len(v) for k, v in tables.items()} == {"A": 27, "B": 27}
    return tables


def fixture():
    shapes = ((4, 9), (9, 3), (9, 3), (3, 2), (3, 2)) * 2 + ((32, 4),)
    avals = tuple(core.ShapedArray(s, jnp.float32) for s in shapes)
    batch = (False,) * 10 + (True,)
    donate = (True, False) * 5 + (False,)
    with GradFuncTransformContext(ManualLayerOption().transform):
        micro, size = trace_jaxpr_with_micro_batch(lu.wrap_init(update), batch, 4, avals)
        full, _ = trace_jaxpr_with_micro_batch(lu.wrap_init(update), batch, 1, avals)
    placements = {name: ManualStageOption(cuts, [(1, 1)] * 2, [(1, 1)] * 2, [{}, {}])
                  for name, cuts in (("A", [[0], [1, 2]]), ("B", [[0, 1], [2]]))}
    prepared = {}
    for name, placement in placements.items():
        mesh = VirtualPhysicalMesh([0], [{"NodeManagerAddress": "127.0.0.1"}], 2)
        prepared[name] = compiler._prepare_pipeline(
            micro, full, size, donate, mesh, 4, "zero_bubble", AutoShardingOption(),
            placement, joint_graph=True)
    return shapes, batch, donate, micro, full, size, placements, prepared


def compute_grid(tables, prepared, *, collect=False):
    caps0 = max(peak[0] for pool in tables.values() for peak in pool.values())
    candidates = sorted({peak[1] for pool in tables.values() for peak in pool.values()})
    eligible = {cap: {name: {order for order, peak in table.items() if peak[1] <= cap}
                      for name, table in tables.items()} for cap in candidates}
    caps = [cap for cap in candidates if eligible[cap]["A"] and eligible[cap]["B"] and
            len(eligible[cap]["A"]) < len(tables["A"])]
    strict = ties = total = strict_a = 0
    witnesses = []
    witness = None
    for delay in DELAYS:
        times = {}
        for name in tables:
            times[name] = []
            for phases in PHASES:
                problem = model(name, prepared[name], 4, phases, delay)
                times[name].append(sorted((evaluate(problem, order).time, order)
                                          for order in tables[name]))
        for cap in caps:
            fits = eligible[cap]
            a_min = [(rs[0], next(r for r in rs if r[1] in fits["A"])) for rs in times["A"]]
            b_min = [(rs[0], next(r for r in rs if r[1] in fits["B"])) for rs in times["B"]]
            for ia, (a0, a1) in enumerate(a_min):
                for ib, (b0, b1) in enumerate(b_min):
                    total += 1
                    if a0[0] >= b0[0]:
                        continue
                    strict_a += 1
                    if b1[0] == a1[0]:
                        ties += 1
                    if b1[0] < a1[0]:
                        strict += 1
                        if collect or witness is None:
                            record = dict(delay=delay, caps=(caps0, cap), profiles=(ia, ib),
                                          uncapped=(a0, b0), capped=(a1, b1),
                                          allowed={n: len(rows) for n, rows in fits.items()})
                            if collect:
                                witnesses.append(record)
                            if witness is None:
                                witness = record
    print(json.dumps(dict(total=total, strictly_faster_A=strict_a, strict_switches=strict,
                          capped_ties=ties, caps_mesh_one=caps, profiles=len(PHASES))))
    return witnesses if collect else witness


def verify(witness, tables, inputs):
    shapes, batch, donate, micro, full, size, placements, _ = inputs
    rng = np.random.default_rng(28401)
    args = tuple(jnp.asarray(rng.normal(0, .2, s), dtype=jnp.float32) for s in shapes)
    reference = update(*args)
    print(json.dumps(dict(witness=witness)), flush=True)
    for mode, winner, order in (("uncapped", "A", witness["uncapped"][0][1]),
                                ("table", "B", witness["capped"][1][1]),
                                ("lazy", "B", witness["capped"][1][1])):
        candidates = tuple(JointZeroBubbleCandidate(
            name, placements[name], PHASES[profile], (1, 0), transfer_seconds=(witness["delay"],),
            update_seconds=(1, 1), logical_memory_peaks=None if mode == "lazy" else tables[name])
                           for name, profile in zip(("A", "B"), witness["profiles"]))
        caps = None if mode == "uncapped" else witness["caps"]
        config, stages = compile_case(
            micro, full, size, donate, batch, JointZeroBubbleStageOption(
                candidates, 64, caps, estimate_singleton_memory=mode == "lazy"), 4)
        assert config.manual_stage_option.forward_stage_layer_ids == placements[winner].forward_stage_layer_ids
        assert config.schedule.joint_order == order
        _, peaks = logical_bytes(config, args)
        assert tuple(peaks[i] for i in range(2)) == tables[winner][order]
        outcomes, _ = interpret(config, stages, args)
        assert len(outcomes) == len(reference)
        for actual, expected in zip(outcomes, reference):
            np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=2e-6)
        print(json.dumps(dict(mode=mode, winner=winner, peaks=peaks)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("switch_log", type=Path)
    data = load_tables(parser.parse_args().switch_log)
    inputs = fixture()
    witness = compute_grid(data, inputs[-1])
    if witness is not None:
        verify(witness, data, inputs)
