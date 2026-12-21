"""Frozen emitter byte footprints under a deterministic timing/cap grid."""
import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path

from jax import core, linear_util as lu
import jax.numpy as jnp
import numpy as np

from alpa import AutoShardingOption, ManualLayerOption, ManualStageOption
from alpa.device_mesh import VirtualPhysicalMesh
from alpa.pipeline_parallel import compile_executable as compiler
from alpa.pipeline_parallel.zb_joint import build_problem, evaluate, search
from alpa.pipeline_parallel.zero_bubble import schedule_tasks
from alpa.util import GradFuncTransformContext, trace_jaxpr_with_micro_batch
from test_joint_cpu_live_bytes import logical_bytes
from test_joint_cpu_numerical import compile_case, interpret
from test_joint_cpu_optimizer_state import momentum_step


PROFILES = (((10, 0, 1), (1, 1, 6)), ((6, 0, 3), (1, 2, 8)),
            ((12, 0, 2), (2, 5, 2)), ((4, 0, 8), (3, 2, 7)))
DELAYS = ((0, 0), (1, 3), (3, 1))
CAPS = ((6720, 4968), (6720, 4200), (6720, 3600), (3600, 4968),
        (6720, 1800), (3600, 1800))


def load_orders(path):
    orders = {"A": {}, "B": {}}
    for line in path.read_text().splitlines():
        if not line.startswith("{"):
            continue
        row = json.loads(line)
        if "order" in row:
            order = tuple(tuple(tuple(task) for task in mesh) for mesh in row["order"])
            orders[row["cut"]][order] = {int(m): n for m, n in row["peaks"].items()}
    assert {name: len(pool) for name, pool in orders.items()} == {"A": 27, "B": 27}
    return orders


def emitter_fixture():
    shapes = ((3, 4), (4, 5), (5, 2)) * 2 + ((96, 3),)
    avals = tuple(core.ShapedArray(s, jnp.float32) for s in shapes)
    batch = (False,) * 6 + (True,)
    donation = (True,) * 6 + (False,)
    with GradFuncTransformContext(ManualLayerOption().transform):
        micro, size = trace_jaxpr_with_micro_batch(lu.wrap_init(momentum_step), batch, 4, avals)
        full, _ = trace_jaxpr_with_micro_batch(lu.wrap_init(momentum_step), batch, 1, avals)
    cuts = {name: ManualStageOption(layers, [(1, 1)] * 2, [(1, 1)] * 2, [{}, {}])
            for name, layers in (("A", [[0], [1, 2]]), ("B", [[0, 1], [2]]))}
    prepared = {}
    for name, placement in cuts.items():
        mesh = VirtualPhysicalMesh([0], [{"NodeManagerAddress": "127.0.0.1"}], 2)
        prepared[name] = compiler._prepare_pipeline(
            micro, full, size, donation, mesh, 4, "zero_bubble", AutoShardingOption(),
            placement, joint_graph=True)
    return micro, full, size, donation, batch, shapes, cuts, prepared


def check_numerical(fixture, selected, peak_vectors):
    micro, full, size, donation, batch, shapes, cuts, _ = fixture
    rng = np.random.default_rng(14291)
    args = tuple(jnp.asarray(rng.normal(0, .2, s), dtype=jnp.float32) for s in shapes)
    reference = momentum_step(*args)
    for name, order in selected:
        config, stages = compile_case(micro, full, size, donation, batch,
                                      replace(cuts[name], zero_bubble_order=order), 4)
        _, peaks = logical_bytes(config, args)
        assert peaks == peak_vectors[name][order]
        actual, _ = interpret(config, stages, args)
        assert len(actual) == len(reference)
        for result, expected in zip(actual, reference):
            np.testing.assert_allclose(result, expected, atol=2e-7, rtol=2e-6)
        print(json.dumps(dict(numerical=name, peaks=peaks, order=order)), flush=True)


def run(path):
    all_orders = load_orders(path)
    fixture = emitter_fixture()
    prepared = fixture[-1]
    counts = dict(strict=0, strict_switch=0, tie_switch=0, infeasible=0, unchanged=0)
    representatives = set()
    adjacency = {"A": ("B",), "B": ("A",)}
    for a, b, delays in product(range(4), range(4), DELAYS):
        caps = None
        problems = {}

        def admission(name, execution):
            order = tuple(tuple(task for task in execution.trace
                                if task[0] == mesh and task[1] != "U") for mesh in range(2))
            peaks = all_orders[name][order]
            fits = caps is None or all(peaks[m] <= caps[m] for m in peaks)
            return ("modeled_fit" if fits else "over_cap"), peaks

        for name, profile in (("A", PROFILES[a]), ("B", PROFILES[b])):
            pipeline = prepared[name]
            updates = tuple((i, m, 1) for i, m in pipeline.apply_grad_placement.items())

            def admit(execution, name=name):
                return admission(name, execution)

            problems[name] = build_problem(name, profile, 4, (delays,), schedule_tasks,
                                           dependency=pipeline.dependency, updates=updates,
                                           memory=admit)
        ranked = sorted((evaluate(problems[name], order).time, name, order)
                        for name, pool in all_orders.items() for order in pool)
        uncapped = ranked[0]
        for caps in CAPS:
            exact = next((entry for entry in ranked if all(
                all_orders[entry[1]][entry[2]][m] <= caps[m] for m in range(2))), None)
            result = search(problems, adjacency, ("A", "B"), budget=64)
            assert len(result.scores) == 54
            winner = result.winner
            actual = (winner.execution.time, winner.placement, winner.order) if winner else None
            assert actual == exact
            if exact is None:
                kind = "infeasible"
            elif exact[0] > uncapped[0]:
                kind = "strict_switch" if exact[1] != uncapped[1] else "strict"
            elif exact[1] != uncapped[1]:
                kind = "tie_switch"
            else:
                kind = "unchanged"
            if kind in ("strict", "strict_switch", "tie_switch") and not counts[kind]:
                representatives.update(((uncapped[1], uncapped[2]), (exact[1], exact[2])))
            counts[kind] += 1
            print(json.dumps(dict(profiles=[a, b], delays=delays, caps=caps, kind=kind,
                                  uncapped=uncapped, capped=exact, score_count=len(result.scores),
                                  minimum_cut_time={n: min(t for t, key, _ in ranked if key == n)
                                                    for n in problems})), flush=True)
    check_numerical(fixture, sorted(representatives), all_orders)
    print(json.dumps(dict(summary=counts, numerical_orders=len(representatives))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("order_log", type=Path)
    run(parser.parse_args().order_log)
