"""Synthetic role-local memory envelopes for fixed integrated linear schedules."""
from causal_memory import ProjectedMemory, Storage
from resource_replay import link_tasks


class NeighborMemory:
    """Model phase storage and independent staging on both adjacent boundaries."""

    def __init__(self, depth, batches):
        tasks = link_tasks([(1, 1, 1)] * depth, batches, [(1, 1)] * (depth - 1))
        self.depth = depth
        self.parents = {}
        self.storage = []
        self.kinds = {}

        def add(role, beginning, end, kind):
            self.kinds[len(self.storage)] = kind
            self.storage.append(Storage(str(role), 0, beginning, end))

        for node, task in tasks.items():
            beginning, end = (node, 0), (node, 1)
            self.parents[beginning] = {(parent, 1) for parent in task.parents}
            self.parents[end] = {beginning}
            family, i, phase, batch = node
            if family == "compute":
                add(i, beginning, end, "scratch_" + phase.lower())
                if phase == "F":
                    b, w = ("B", "W") if i else ("BW", "BW")
                    add(i, beginning, (("compute", i, b, batch), 1), "b_only")
                    add(i, beginning, (("compute", i, w, batch), 1), "w_live")
                elif phase == "B":
                    add(i, beginning, (("compute", i, "W", batch), 1), "bridge")
            else:
                source, target = (i, i+1) if phase == 0 else (i+1, i)
                dst_phase = "F" if phase == 0 else ("B" if target else "BW")
                add(source, (task.parents[0], 1), end, (i, phase))
                add(target, beginning, (("compute", target, dst_phase, batch), 1), (i, phase))
        self.model = ProjectedMemory(self.parents, self.storage)

    def role_sizes(self, index, manifest, inbound, outbound):
        """Inbound and outbound give F/B staging bytes on the left/right cuts."""
        sizes = {}
        for entry in self.model.by_device[str(index)]:
            kind = self.kinds[entry]
            if kind == "scratch_bw":
                value = max(manifest.scratch_b, manifest.scratch_w)
            elif isinstance(kind, str):
                value = getattr(manifest, kind)
            else:
                edge, direction = kind
                value = (inbound if edge < index else outbound)[direction]
            sizes[entry] = value
        return sizes

    def role_peak(self, index, manifest, inbound=(0, 0), outbound=(0, 0)):
        sizes = self.role_sizes(index, manifest, inbound, outbound)
        transient, _ = self.model.query_device(str(index), sizes)
        # The apply-update temporary runs outside the pipeline DAG at drain.
        return manifest.persistent + max(transient, manifest.update)
