"""Worst-case device liveness across legal orders of an explicit event graph."""
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Storage:
    device: str
    size: int
    allocate: object
    release: object


def validate_events(parents):
    children = {event: [] for event in parents}
    missing = {event: len(deps) for event, deps in parents.items()}
    for event, deps in parents.items():
        for dep in deps:
            if dep not in parents:
                raise ValueError(f"Unknown dependency {dep}")
            children[dep].append(event)
    ready = deque(event for event, count in missing.items() if count == 0)
    order = []
    while ready:
        event = ready.popleft()
        order.append(event)
        for child in children[event]:
            missing[child] -= 1
            if not missing[child]:
                ready.append(child)
    if len(order) != len(parents):
        raise ValueError("Expected an acyclic dependency graph")
    return order


def maximum_prefix(parents, weights):
    """Return the maximum weighted predecessor-closed prefix and a witness."""
    nodes = {event: i for i, event in enumerate(parents)}
    n = len(nodes)
    source, sink = n, n+1
    residual = [{} for _ in range(n+2)]

    def edge(a, b, capacity):
        residual[a][b] = residual[a].get(b, 0) + capacity
        residual[b].setdefault(a, 0)

    positive = sum(max(0, weights.get(event, 0)) for event in parents)
    for event, deps in parents.items():
        node = nodes[event]
        value = weights.get(event, 0)
        if value > 0:
            edge(source, node, value)
        elif value < 0:
            edge(node, sink, -value)
        for dep in deps:
            edge(node, nodes[dep], positive+1)

    flow = 0
    while True:
        previous = {source: None}
        queue = deque([source])
        while queue and sink not in previous:
            node = queue.popleft()
            for child, capacity in residual[node].items():
                if capacity > 0 and child not in previous:
                    previous[child] = node
                    queue.append(child)
        if sink not in previous:
            break
        path = []
        node = sink
        while node != source:
            parent = previous[node]
            path.append((parent, node))
            node = parent
        added = min(residual[a][b] for a, b in path)
        for a, b in path:
            residual[a][b] -= added
            residual[b][a] += added
        flow += added

    witness = {event for event, index in nodes.items() if index in previous}
    return positive-flow, witness


def ancestry_masks(parents, order, index):
    """Encode each node's causal ancestry, including the node itself."""
    masks = {}
    for event in order:
        mask = index[event]
        for parent in parents[event]:
            mask |= masks[parent]
        masks[event] = mask
    return masks


def validate_storage(item, index, masks):
    if type(item.size) is not int or item.size < 0:
        raise ValueError("Expected nonnegative integer storage bytes")
    if item.allocate not in index or item.release not in index or item.allocate == item.release:
        raise ValueError("Storage requires distinct known allocation and release events")
    if not masks[item.release] & index[item.allocate]:
        raise ValueError("Storage release is not causally after allocation")


def peak_bound(parents, storage):
    """Maximum high-water for each device under the declared storage graph."""
    order = validate_events(parents)
    storage = list(storage)
    index = {event: 1 << position for position, event in enumerate(order)}
    masks = ancestry_masks(parents, order, index)
    for item in storage:
        validate_storage(item, index, masks)

    weights = {}
    for item in storage:
        device = weights.setdefault(item.device, {})
        device[item.allocate] = device.get(item.allocate, 0) + item.size
        device[item.release] = device.get(item.release, 0) - item.size
    return {device: maximum_prefix(parents, values) for device, values in weights.items()}


def project_dependencies(parents, order, selected):
    """Contract paths through omitted vertices in topological order."""
    retained = {}
    nearest = {}
    for node in order:
        deps = set()
        for parent in parents[node]:
            deps.update(nearest[parent])
        if node in selected:
            retained[node] = deps
            nearest[node] = {node}
        else:
            nearest[node] = deps
    return retained


class ProjectedMemory:
    """Prepare a causal graph once for repeated physical byte assignments."""

    def __init__(self, parents, storage):
        self.parents = parents
        self.storage = tuple(storage)
        order = validate_events(parents)
        positions = {event: 1 << i for i, event in enumerate(order)}
        ancestors = ancestry_masks(parents, order, positions)
        by_device = {}
        for i, item in enumerate(self.storage):
            validate_storage(item, positions, ancestors)
            by_device.setdefault(item.device, []).append(i)
        self.by_device = by_device
        self.graphs = {}
        for device, entries in by_device.items():
            endpoints = {edge for i in entries
                         for edge in (self.storage[i].allocate, self.storage[i].release)}
            self.graphs[device] = project_dependencies(parents, order, endpoints)

    def query_device(self, device, sizes):
        weights = {}
        for i in self.by_device[device]:
            size = sizes[i]
            if type(size) is not int or size < 0:
                raise ValueError("Expected nonnegative integer storage bytes")
            item = self.storage[i]
            weights[item.allocate] = weights.get(item.allocate, 0) + size
            weights[item.release] = weights.get(item.release, 0) - size
        return maximum_prefix(self.graphs[device], weights)

    def query(self, sizes):
        if len(sizes) != len(self.storage):
            raise ValueError("Expected one size per physical storage interval")
        return {device: self.query_device(device, sizes) for device in self.graphs}

    def lift(self, witness):
        frontier = list(witness)
        full = set(frontier)
        while frontier:
            for parent in self.parents[frontier.pop()]:
                if parent not in full:
                    full.add(parent)
                    frontier.append(parent)
        return full
