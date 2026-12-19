"""Experimental split-backward scheduling for linear training pipelines."""


class UnsplittableStage(ValueError):
    """This backward graph cannot be partitioned into valid B and W tasks."""


def schedule_tasks(n, batches, dependency, apply_placement):
    """Issue one ready task per mesh per tick, in B, F, W priority order.

    Stage order is F0...F(n-1), B(n-1)...B1, W(n-1)...W0. Mesh 0
    doesn't send a gradient upstream, so its full backward is W0.
    """
    count = 3 * n - 1
    if n < 2 or batches < 1 or len(dependency) != count + len(apply_placement):
        raise ValueError("Expected a split pipeline on at least two meshes")
    parents = [[j for j, edge in enumerate(row) if edge]
               for row in dependency[:count]]
    queues = []
    for i in range(n):
        weight = count - 1 - i
        order = [i, weight]
        parents[weight].append(i)
        if i:
            backward = 2 * n - 1 - i
            order.insert(0, backward)
            parents[backward].append(i)
            # W may be independent of B in the dataflow graph.
            parents[weight].append(backward)
        queues.append(order)

    finished = [0] * count
    ticks = []
    remaining = count * batches
    while remaining:
        tick = [None] * n
        for mesh, order in enumerate(queues):
            for stage in order:
                batch = finished[stage]
                if batch == batches:
                    continue
                # Bound outstanding forwards by the peak 1F1B batch count.
                if stage == mesh and batch - finished[order[-1]] >= n:
                    continue
                if all(finished[p] > batch for p in parents[stage]):
                    tick[mesh] = (batch, stage)
                    break
        if not any(tick):
            raise ValueError("Deadlock in zero_bubble stage dependencies")
        for task in tick:
            if task:
                finished[task[1]] += 1
                remaining -= 1
        ticks.append(tick)

    apply = [None] * n
    for stage, mesh in apply_placement.items():
        if apply[mesh] is not None or stage < count or stage >= len(dependency):
            raise ValueError("Invalid zero_bubble apply-gradient placement")
        apply[mesh] = (batches - 1, stage)
    ticks.append(apply)
    return ticks


def partition(eqns, outputs, upstream, is_var):
    """Reverse-slice B and expose shared B results as inputs to W.

    outputs maps each external stage result to its internal SSA value.
    No operation is recomputed, including operations with multiple results.
    """
    b_out = {k: v for k, v in outputs.items() if k in upstream}
    w_out = {k: v for k, v in outputs.items() if k not in upstream}
    if not b_out or not w_out:
        raise UnsplittableStage(
            "zero_bubble needs both upstream and local gradients "
            "on every noninitial mesh")
    needed = {v for v in b_out.values() if is_var(v)}
    early, late = [], []
    for eqn in reversed(eqns):
        if any(v in needed for v in eqn.outvars):
            early.append(eqn)
            needed.update(v for v in eqn.invars if is_var(v))
        else:
            late.append(eqn)
    early.reverse()
    late.reverse()
    used = {v for eqn in late for v in eqn.invars if is_var(v)}
    used.update(v for v in w_out.values() if is_var(v))
    shared = [v for eqn in early for v in eqn.outvars if v in used]
    return early, late, b_out, w_out, shared


def split_backward_stage(stage, upstream, fresh, index):
    """Split one merged backward stage for either profiling or execution."""
    from jax.core import Var, DropVar, named_call_p
    from alpa.pipeline_parallel.computation import JaxPipelineComputation
    from alpa.pipeline_parallel.primitive_def import mark_pipeline_jaxpreqn
    from alpa.util import clone_jaxpr_eqn

    def is_var(v):
        return isinstance(v, Var) and not isinstance(v, DropVar)

    def lookup(env, v):
        return env.get(v, v) if is_var(v) else v

    def flatten(body, env, flat):
        # Stage construction wraps merged layers in nested named calls.
        # Inline those calls with fresh SSA names before tracing dependencies.
        for eqn in body:
            inputs = [lookup(env, x) for x in eqn.invars]
            if eqn.effects:
                raise UnsplittableStage("zero_bubble requires pure backward equations")
            if eqn.primitive is named_call_p:
                inner = eqn.params["call_jaxpr"]
                if inner.constvars:
                    raise UnsplittableStage("Expected lifted named-call constants")
                local = dict(zip(inner.invars, inputs))
                flatten(inner.eqns, local, flat)
                results = [lookup(local, v) for v in inner.outvars]
            else:
                results = [fresh(v.aval) if is_var(v) else v for v in eqn.outvars]
                flat.append(clone_jaxpr_eqn(eqn, inputs, results))
            env.update(zip(eqn.outvars, results))

    def build(name, body, outputs, constants, bridges):
        defined = {v for eqn in body for v in eqn.outvars}
        reads = [v for eqn in body for v in eqn.invars] + list(outputs.values())
        external = dict.fromkeys(v for v in reads if is_var(v) and v not in defined)
        consts = {v: constants[v] for v in external if v in constants}
        args = [v for v in external if v not in consts]
        inputs = [bridges.get(v, v) for v in args]
        local = {v: fresh(v.aval) for v in args}
        start = mark_pipeline_jaxpreqn(inputs, list(local.values()), name, "start")
        eqns = [clone_jaxpr_eqn(e, [lookup(local, v) for v in e.invars])
                for e in body]
        end = mark_pipeline_jaxpreqn([lookup(local, v) for v in outputs.values()],
                                     list(outputs), name, "end")
        return JaxPipelineComputation(name, inputs, list(outputs),
                                      [start] + eqns + [end], consts)

    start, end = stage.eqns[0], stage.eqns[-1]
    env = dict(zip(start.outvars, start.invars))
    flat = []
    flatten(stage.eqns[1:-1], env, flat)
    outputs = {out: lookup(env, val)
               for out, val in zip(end.outvars, end.invars) if is_var(out)}
    b, w, b_out, w_out, shared = partition(flat, outputs, upstream, is_var)
    bridges = {v: fresh(v.aval) for v in shared}
    b_out.update((external, local) for local, external in bridges.items())
    return (build(f"zb_b_{index}", b, b_out, stage.consts_dir, {}),
            build(f"zb_w_{index}", w, w_out, stage.consts_dir, bridges))


def split_backward_stages(stages, n, fresh):
    """Convert Alpa's paired stages before apply-gradient slicing and donation."""
    if n < 2 or len(stages) != 2 * n:
        raise ValueError("zero_bubble needs paired forward/backward stages "
                         "on at least two meshes")

    early, late = [], []
    for index in range(n, 2 * n - 1):
        upstream = {v for prev in stages[index + 1:] for v in prev.invars}
        b, w = split_backward_stage(stages[index], upstream, fresh, index)
        early.append(b)
        late.append(w)

    placement = list(range(n)) + list(range(n - 1, 0, -1)) + list(reversed(range(n)))
    return list(stages[:n]) + early + late + [stages[-1]], placement
