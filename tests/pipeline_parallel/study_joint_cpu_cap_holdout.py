"""Independent emitted CPU fixtures for fixed-split and joint recall."""
from collections import Counter
from dataclasses import replace
from itertools import product
import json

from jax import core, linear_util as lu
import jax.numpy as jnp
import numpy as np

from alpa import AutoShardingOption, ManualLayerOption, ManualStageOption, mark_pipeline_boundary, value_and_grad
from alpa.device_mesh import VirtualPhysicalMesh
from alpa.pipeline_parallel import compile_executable as compiler
from alpa.pipeline_parallel.zb_joint import build_problem, evaluate, search
from alpa.pipeline_parallel.zero_bubble import schedule_tasks
from alpa.util import GradFuncTransformContext, trace_jaxpr_with_micro_batch
from test_joint_cpu_live_bytes import logical_bytes
from test_joint_cpu_numerical import compile_case, interpret


FIXTURES = (((4, 6, 3, 5), 3), ((5, 3, 7, 2), 5), ((3, 8, 3, 6, 2), 4))
BUDGETS = (8, 16, 32)


def momentum_step(*args):
    n = (len(args) - 1) // 2
    weights = args[:n]
    velocity = args[n:-1]

    def loss(*params):
        hidden = args[-1]
        for i, param in enumerate(params):
            hidden = hidden @ param
            if i + 1 < n:
                hidden = jnp.tanh(hidden)
                mark_pipeline_boundary()
        return jnp.mean(hidden ** 2)

    _, gradients = value_and_grad(loss, argnums=tuple(range(n)))(*weights)
    state = tuple(.8 * previous + gradient for previous, gradient in zip(velocity, gradients))
    return tuple(weight - .1 * delta for weight, delta in zip(weights, state)) + state


def run():
    overall = {budget: Counter() for budget in BUDGETS}
    for case, (widths, batches) in enumerate(FIXTURES):
        weights = tuple(zip(widths, widths[1:]))
        n = len(weights)
        shapes = weights * 2 + ((7 * batches, widths[0]),)
        inputs = tuple(core.ShapedArray(s, jnp.float32) for s in shapes)
        donated = (True,) * (n * 2) + (False,)
        is_batch = (False,) * (n * 2) + (True,)
        rng = np.random.default_rng(17391 + case)
        args = tuple(jnp.asarray(rng.normal(0, .2, s), dtype=jnp.float32) for s in shapes)
        reference = momentum_step(*args)
        with GradFuncTransformContext(ManualLayerOption().transform):
            micro, size = trace_jaxpr_with_micro_batch(lu.wrap_init(momentum_step), is_batch,
                                                       batches, inputs)
            full, _ = trace_jaxpr_with_micro_batch(lu.wrap_init(momentum_step), is_batch, 1, inputs)
        options, prepared, tables, emitted = {}, {}, {}, {}
        names = tuple(str(cut) for cut in range(1, n))
        for name in names:
            cut = int(name)
            option = options[name] = ManualStageOption(
                [list(range(cut)), list(range(cut, n))], [(1, 1)] * 2, [(1, 1)] * 2, [{}, {}])
            mesh = VirtualPhysicalMesh([0], [{"NodeManagerAddress": "127.0.0.1"}], 2)
            prepared[name] = compiler._prepare_pipeline(
                micro, full, size, donated, mesh, batches, "zero_bubble",
                AutoShardingOption(), option, joint_graph=True)
            graph = model(name, prepared[name], batches, ((1, 0, 1), (1, 1, 1)), (0, 0))
            exhaustive = search({name: graph}, {name: ()}, (name,), budget=2048)
            assert len(exhaustive.scores) < 2048
            tables[name] = {}
            for score in exhaustive.scores:
                config, stages = compile_case(micro, full, size, donated, is_batch,
                                              replace(option, zero_bubble_order=score.order), batches)
                _, peaks = logical_bytes(config, args)
                tables[name][score.order] = peaks
                emitted[name, score.order] = config, stages
                print(json.dumps(dict(fixture=case, cut=name, order=score.order, peaks=peaks)))
            check_numerical(emitted[name, graph.existing_order], args, reference)
        count = sum(map(len, tables.values()))
        values = [sorted({p[m] for table in tables.values() for p in table.values()})
                  for m in range(2)]
        maxima = tuple(r[-1] for r in values)
        medians = tuple(r[(len(r) - 1) // 2] for r in values)
        minima = tuple(r[0] for r in values)
        caps_grid = tuple(dict.fromkeys((maxima, (medians[0], maxima[1]),
                                        (maxima[0], medians[1]), medians, minima)))
        neighbors = {name: tuple(i for i in names if i != name) for name in names}
        verified = set()
        print(json.dumps(dict(fixture=case, widths=widths, batches=batches, total_orders=count,
                              caps=caps_grid)), flush=True)
        for bias, delays in product((1, 2), ((0, 0), (2, 1), (1, 2))):
            base = {}
            for name in names:
                cut = int(name)
                phases = ((bias * (cut + 2), 0, cut + 1),
                          (n - cut + 1, bias + n - cut, 2 * (n - cut) + 1))
                base[name] = model(name, prepared[name], batches, phases, delays)
            ranked = sorted((evaluate(base[name], order).time, name, order)
                            for name, table in tables.items() for order in table)
            for caps in caps_grid:
                def fits(peaks):
                    return all(peaks[i] <= cap for i, cap in enumerate(caps))

                def admit(name, execution):
                    order = tuple(tuple(t for t in execution.trace if t[0] == m and t[1] != "U")
                                  for m in range(2))
                    peaks = tables[name][order]
                    return ("modeled_fit" if fits(peaks) else "over_cap"), peaks

                problems = {name: replace(problem, memory=lambda run, name=name: admit(name, run))
                            for name, problem in base.items()}
                exact = next((s for s in ranked if fits(tables[s[1]][s[2]])), None)
                if exact and exact[1] not in verified:
                    check_numerical(emitted[exact[1:]], args, reference)
                    verified.add(exact[1])
                for budget in BUDGETS:
                    joint = search(problems, neighbors, names, budget=budget)
                    chunks = tuple(search(problems, neighbors, (name,),
                                          budget=budget // len(names) + (i < budget % len(names)),
                                          change_placement=False)
                                   for i, name in enumerate(names))
                    assert sum(len(r.scores) for r in chunks) <= budget
                    assert len(joint.scores) <= budget
                    balanced = min((r.winner for r in chunks if r.winner),
                                   key=lambda s: (s.execution.time, s.placement, s.order), default=None)
                    row = {"fixture": case, "bias": bias, "delay": delays, "caps": caps,
                           "budget": budget, "oracle": exact[:2] if exact else None}
                    for label, winner in (("joint", joint.winner), ("balanced", balanced)):
                        if winner:
                            assert exact and winner.execution.time >= exact[0] and fits(winner.peaks)
                        row[label] = dict(gap=winner.execution.time - exact[0] if winner else None,
                                          candidate=winner.placement if winner else None,
                                          scores=len(joint.scores) if label == "joint" else
                                          sum(len(r.scores) for r in chunks))
                        if exact:
                            overall[budget][label + "_feasible"] += bool(winner)
                            overall[budget][label + "_optimal"] += bool(
                                winner and winner.execution.time == exact[0])
                    if exact:
                        overall[budget]["feasible"] += 1
                    print(json.dumps(row), flush=True)
    print(json.dumps(dict(summary=overall)))


def model(name, prepared, batches, phases, delays):
    updates = tuple((i, m, 1) for i, m in prepared.apply_grad_placement.items())
    return build_problem(name, phases, batches, (delays,), schedule_tasks,
                         dependency=prepared.dependency, updates=updates)


def check_numerical(emitted, args, expected):
    actual, _ = interpret(*emitted, args)
    assert len(actual) == len(expected)
    for got, reference in zip(actual, expected):
        np.testing.assert_allclose(got, reference, rtol=2e-6, atol=2e-7)


if __name__ == "__main__":
    run()
