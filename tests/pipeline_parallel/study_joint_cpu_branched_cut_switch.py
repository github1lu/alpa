"""Two different branched cuts under emitted logical-memory caps."""
from dataclasses import replace
import json

from jax import core, linear_util as lu
import jax.numpy as jnp
import numpy as np

from alpa import (AutoShardingOption, JointZeroBubbleCandidate, JointZeroBubbleStageOption,
                  ManualLayerOption, ManualStageOption, mark_pipeline_boundary, value_and_grad)
from alpa.device_mesh import VirtualPhysicalMesh
from alpa.pipeline_parallel import compile_executable as compiler
from alpa.pipeline_parallel.zb_joint import search
from alpa.util import GradFuncTransformContext, trace_jaxpr_with_micro_batch
from study_joint_cpu_cap_holdout import model
from test_joint_cpu_live_bytes import logical_bytes
from test_joint_cpu_numerical import compile_case, interpret


def update(*args):
    params, momentum, data = args[:5], args[5:10], args[-1]

    def loss(w0, w1, w2, w3, w4):
        wide = data @ w0
        p, q = jnp.tanh(wide), jnp.cos(wide)
        mark_pipeline_boundary()
        narrow = p @ w1 + q @ w2
        p, q = jnp.tanh(narrow), jnp.cos(narrow)
        mark_pipeline_boundary()
        return jnp.mean((p @ w3 + q @ w4) ** 2)

    _, gradients = value_and_grad(loss, argnums=tuple(range(5)))(*params)
    state = tuple(.8 * old + grad for old, grad in zip(momentum, gradients))
    return tuple(p - .1 * v for p, v in zip(params, state)) + state


def run():
    shapes = ((4, 9), (9, 3), (9, 3), (3, 2), (3, 2)) * 2 + ((32, 4),)
    avals = tuple(core.ShapedArray(s, jnp.float32) for s in shapes)
    batch = (False,) * 10 + (True,)
    donation = (True, False) * 5 + (False,)
    rng = np.random.default_rng(27211)
    args = tuple(jnp.asarray(rng.normal(0, .2, s), dtype=jnp.float32) for s in shapes)
    expected = update(*args)
    with GradFuncTransformContext(ManualLayerOption().transform):
        micro, size = trace_jaxpr_with_micro_batch(lu.wrap_init(update), batch, 4, avals)
        full, _ = trace_jaxpr_with_micro_batch(lu.wrap_init(update), batch, 1, avals)

    tables, candidates, ranks, order_names = {}, [], [], {}
    update_seconds = (1, 1)
    for name, cut, phases in (("A", [[0], [1, 2]], ((10, 0, 1), (1, 1, 6))),
                              ("B", [[0, 1], [2]], ((12, 0, 2), (2, 5, 2)))):
        placement = ManualStageOption(cut, [(1, 1)] * 2, [(1, 1)] * 2, [{}, {}])
        mesh = VirtualPhysicalMesh([0], [{"NodeManagerAddress": "127.0.0.1"}], 2)
        pipeline = compiler._prepare_pipeline(
            micro, full, size, donation, mesh, 4, "zero_bubble",
            AutoShardingOption(), placement, joint_graph=True)
        shared = set(pipeline.stages[0].outvars) & set(pipeline.stages[3].invars)
        assert len(shared) >= 2
        graph = model(name, pipeline, 4, phases, (0, 0))
        complete = search({name: graph}, {name: ()}, (name,), budget=64)
        assert complete.termination == "frontier_exhausted"
        tables[name] = table = {}
        order_names[tuple(map(tuple, cut))] = name
        for score in complete.scores:
            config, _ = compile_case(micro, full, size, donation, batch,
                                     replace(placement, zero_bubble_order=score.order), 4)
            _, peaks = logical_bytes(config, args)
            rank = score.execution.time, name, score.order
            ranks.append(rank)
            table[score.order] = tuple(peaks[i] for i in range(2))
            print(json.dumps(dict(cut=name, shared=len(shared), order=score.order,
                                  time=score.execution.time, peaks=table[score.order])))
        candidates.append(JointZeroBubbleCandidate(name, placement, phases, (1, 0),
                                                   update_seconds=update_seconds,
                                                   logical_memory_peaks=table))
    ranks.sort()
    strict = ranks[0][1] == "A" and ranks[0][0] < min(row[0] for row in ranks if row[1] == "B")
    maxima = tuple(max(v[m] for table in tables.values() for v in table.values()) for m in range(2))
    minima_B = tuple(min(v[m] for v in tables["B"].values()) for m in range(2))

    def fits(row, caps):
        return all(a <= b for a, b in zip(tables[row[1]][row[2]], caps))

    witness = None
    for caps in ((maxima[0], minima_B[1]), (minima_B[0], maxima[1])):
        allowed = [row for row in ranks if fits(row, caps)]
        if allowed and all(row[1] == "B" for row in allowed):
            witness = caps, allowed[0]
            break
    if not strict or witness is None:
        print(json.dumps(dict(status="no_witness", strict=strict, tested_maxima=maxima,
                              tested_minima_B=minima_B, available=bool(witness))))
        return
    caps, capped = witness
    print(json.dumps(dict(status="strict_switch", caps=caps, oracle_uncapped=ranks[0][:2],
                          oracle_capped=capped[:2], models=len(ranks))))
    for mode, target in (("uncapped", ranks[0]), ("table", capped), ("lazy", capped)):
        cand = tuple(candidates if mode != "lazy" else
                     [replace(c, logical_memory_peaks=None) for c in candidates])
        option = JointZeroBubbleStageOption(cand, 64, None if mode == "uncapped" else caps,
                                            estimate_singleton_memory=mode == "lazy")
        config, stages = compile_case(micro, full, size, donation, batch, option, 4)
        name = order_names[tuple(map(tuple, config.manual_stage_option.forward_stage_layer_ids))]
        assert (name, config.schedule.joint_order) == target[1:]
        _, found = logical_bytes(config, args)
        assert tuple(found[m] for m in range(2)) == tables[name][target[2]]
        actual, _ = interpret(config, stages, args)
        assert len(actual) == len(expected)
        for value, reference in zip(actual, expected):
            np.testing.assert_allclose(value, reference, atol=2e-7, rtol=2e-6)
        print(json.dumps(dict(mode=mode, winner=name, time=target[0], emitted=found)))


if __name__ == "__main__":
    run()
