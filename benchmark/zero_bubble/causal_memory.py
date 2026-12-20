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


def peak_bound(parents, storage):
    """Maximum high-water for each device under the declared storage graph."""
    order = validate_events(parents)
    storage = list(storage)
    # Each event's bitset contains its ancestors and itself. A single
    # forward pass checks the release of all tracked storage intervals.
    masks = {}
    index = {event: 1 << position for position, event in enumerate(order)}
    for event in order:
        mask = index[event]
        for parent in parents[event]:
            mask |= masks[parent]
        masks[event] = mask

    for item in storage:
        if type(item.size) is not int or item.size < 0:
            raise ValueError("Expected nonnegative integer storage bytes")
        if item.allocate not in index or item.release not in index or item.allocate == item.release:
            raise ValueError("Storage requires distinct known allocation and release events")
        if not masks[item.release] & index[item.allocate]:
            raise ValueError("Storage release is not causally after allocation")

    weights = {}
    for item in storage:
        device = weights.setdefault(item.device, {})
        device[item.allocate] = device.get(item.allocate, 0) + item.size
        device[item.release] = device.get(item.release, 0) - item.size
    return {device: maximum_prefix(parents, values) for device, values in weights.items()}
