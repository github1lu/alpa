"""Experimental pre-sharding logical tensor peaks for two singleton meshes."""
from dataclasses import dataclass
from math import prod

from alpa.pipeline_parallel.zb_joint import UnsupportedGraph


@dataclass(frozen=True)
class _Operation:
    reads: tuple = ()
    writes: tuple = ()
    aliases: tuple = ()


def singleton_logical_peaks(pipeline, schedule, batch_invars):
    """Estimate logical bytes in the compiler's instruction order.

    This model has no compiler scratch, asynchronous pins, or physical
    allocator accounting. Resharding between singleton meshes allocates one
    destination buffer, with a source read and no additional scratch.
    """
    if (len(pipeline.meshes) != 2 or any(mesh.num_devices != 1 for mesh in pipeline.meshes)
            or pipeline.concat_vars_mapping or pipeline.allreduce_groups):
        raise UnsupportedGraph("Logical estimator requires two singleton meshes without concat or collectives")
    if len(batch_invars) != len(pipeline.global_invars):
        raise ValueError("Batch flags must align with graph inputs")
    if (len(pipeline.donate_invars) != len(pipeline.stages) or
            len(set(pipeline.global_outvars)) != len(pipeline.global_outvars)):
        raise UnsupportedGraph("Repeated returned identities or misaligned stage donations")
    mesh_by_stage = {stage: next(iter(schedule.stage_placement(stage)))
                     for stage in range(len(pipeline.stages))}
    global_inputs = dict(zip(pipeline.global_invars, batch_invars))
    accumulation = pipeline.accumulator_mapping
    batch_count = schedule.num_batch
    handles, sizes = {}, []
    init = [set(), set()]
    ops = [[], []]
    seeds = [set(), set()]
    donations = [{}, {}]
    output_owners = {var: set() for var in pipeline.global_outvars}

    def key(var, batch):
        if var in global_inputs and not global_inputs[var]:
            return var, 0
        if var in accumulation and batch:
            return accumulation[var], batch - 1
        return var, batch

    def allocate(var, batch, mesh):
        handle = len(sizes)
        sizes.append(prod(var.aval.shape) * var.aval.dtype.itemsize)
        handles.setdefault(key(var, batch), {})[mesh] = handle
        return handle

    for stage_id, stage in enumerate(pipeline.stages):
        mesh = mesh_by_stage[stage_id]
        flags = pipeline.donate_invars[stage_id]
        if (len(flags) != len(stage.invars) or any(flags[len(stage.outvars):]) or
                len(set(stage.outvars)) != len(stage.outvars)):
            raise UnsupportedGraph("Output identities or donation indices are unsupported")
        for var in stage.outvars:
            if var in output_owners:
                output_owners[var].add(mesh)
        for var in stage.invars:
            if var in accumulation:
                existing = handles.get(key(var, 0), {})
                if mesh in existing:
                    raise UnsupportedGraph("Multiple accumulation owners on one mesh")
                seed = allocate(var, 0, mesh)
                seeds[mesh].add(seed)
                init[mesh].add(seed)
            elif var in global_inputs:
                for batch in range(batch_count if global_inputs[var] else 1):
                    if mesh not in handles.get(key(var, batch), {}):
                        init[mesh].add(allocate(var, batch, mesh))

    for tick in schedule.schedules:
        runs = []
        for mesh, task in enumerate(tick):
            if task is None:
                continue
            batch, stage_id = task
            stage = pipeline.stages[stage_id]
            if set(stage.invars) & set(stage.outvars):
                raise UnsupportedGraph("In-place Jaxpr variable identity is unsupported")
            reads = []
            for var in stage.invars:
                locations = handles.get(key(var, batch), {})
                if mesh not in locations:
                    if not locations:
                        raise UnsupportedGraph("Stage input has no known source buffer")
                    owner, source = next(iter(locations.items()))
                    received = allocate(var, batch, mesh)
                    ops[mesh].append(_Operation(writes=(received,)))
                    ops[owner].append(_Operation(reads=(source,)))
                reads.append(handles[key(var, batch)][mesh])
            writes = tuple(allocate(var, batch, mesh) for var in stage.outvars)
            aliases = []
            for index, donation in enumerate(pipeline.donate_invars[stage_id]):
                if not donation:
                    continue
                source, target = reads[index], writes[index]
                if source in donations[mesh] or sizes[source] != sizes[target]:
                    raise UnsupportedGraph("Unsupported donation alias")
                donations[mesh][source] = target
                aliases.append((source, target))
            runs.append((mesh, _Operation(tuple(reads), writes, tuple(aliases))))
        for mesh, run in runs:
            ops[mesh].append(run)

    retained_outputs = [set(), set()]
    for var, owners in output_owners.items():
        locations = handles.get(key(var, batch_count - 1), {})
        if not owners or not owners <= locations.keys():
            raise UnsupportedGraph("Returned value lacks a modeled producer")
        for mesh in owners:
            retained_outputs[mesh].add(locations[mesh])

    result = {}
    for mesh, operations in enumerate(ops):
        retained = retained_outputs[mesh]
        for initial in seeds[mesh]:
            while initial in donations[mesh]:
                initial = donations[mesh][initial]
            retained.add(initial)
        last = {handle: index for index, op in enumerate(operations) for handle in op.reads}
        live = set(init[mesh])
        resident = peak = sum(sizes[h] for h in live)
        for index, op in enumerate(operations):
            if not set(op.reads) <= live:
                raise UnsupportedGraph("Read of a retired or unknown abstract buffer")
            for source, target in op.aliases:
                live.remove(source)
                live.add(target)
            alias_targets = {target for _, target in op.aliases}
            created = set(op.writes) - alias_targets
            resident += sum(sizes[h] for h in created)
            live.update(created)
            peak = max(peak, resident)
            freed = {h for h in op.reads if last[h] == index and
                     h not in retained and h not in donations[mesh]}
            resident -= sum(sizes[h] for h in freed)
            live.difference_update(freed)
        result[mesh] = peak
    return result
