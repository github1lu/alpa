"""Independent small linear-pipeline reference. Uses per-mesh queue heads."""
from itertools import product
from math import comb, prod


def local_orders(mesh, batches, depth):
    phases = ("F", "B", "W") if mesh else ("F", "BW")

    def walk(counts, prefix):
        if len(prefix) == len(phases) * batches:
            yield prefix
            return
        for index, phase in enumerate(phases):
            batch = counts[index]
            if batch == batches:
                continue
            if phase == "F" and counts[0] - counts[-1] == depth:
                continue
            if phase != "F" and counts[index - 1] <= batch:
                continue
            advanced = counts[:index] + (batch + 1,) + counts[index + 1:]
            yield from walk(advanced, prefix + ((mesh, phase, batch),))

    yield from walk((0,) * len(phases), ())


def replay(phases, batches, delays, orders, updates=()):
    """Scan queue heads and advance completion events without building a DAG."""
    depth = len(phases)
    next_index = [0] * depth
    completions = {}
    clocks = [0] * depth
    next_batch = {}
    credit = [0] * depth
    expected = (3 * depth - 1) * batches
    if len(orders) != depth or sum(map(len, orders)) != expected:
        return None

    for _ in range(expected):
        available = []
        for i, order in enumerate(orders):
            if next_index[i] == len(order):
                continue
            task = order[next_index[i]]
            mesh, op, b = task
            legal = ("F", "B", "W") if i else ("F", "BW")
            if (mesh != i or op not in legal or not 0 <= b < batches or
                    next_batch.get((i, op), 0) != b):
                return None
            start = clocks[i]
            dependencies = []
            if op == "F" and i:
                dependencies.append(((i - 1, "F", b), delays[i - 1][0]))
            if op in ("B", "BW"):
                dependencies.append(((i, "F", b), 0))
                if i + 1 < depth:
                    dependencies.append(((i + 1, "B", b), delays[i][1]))
            if op == "W":
                dependencies.append(((i, "B", b), 0))
            delta = {"F": 1, "B": 0, "W": -1, "BW": -1}[op]
            if not 0 <= credit[i] + delta <= depth:
                return None
            for parent, lag in dependencies:
                if parent not in completions:
                    break
                start = max(start, completions[parent] + lag)
            else:
                available.append((start, i, task, delta))
        if not available:
            return None
        start, i, task, delta = min(available)
        f, b, w = phases[i]
        duration = {"F": f, "B": b, "W": w, "BW": b + w}[task[1]]
        clocks[i] = completions[task] = start + duration
        next_batch[i, task[1]] = task[2] + 1
        next_index[i] += 1
        credit[i] += delta
    return max(clocks) + max(updates, default=0)


def enumerate_pairs(phases, batches, delays, updates=(), ceiling=100_000):
    depth = len(phases)
    # Interleaving upper bound before producer/credit filtering.
    upper = comb(2 * batches, batches) * (
        comb(3 * batches, batches) * comb(2 * batches, batches)) ** (depth - 1)
    spaces = [tuple(local_orders(i, batches, depth)) for i in range(depth)]
    if prod(map(len, spaces)) > ceiling:
        raise ValueError(f"Oracle space exceeds ceiling (unfiltered bound {upper})")
    for order in product(*spaces):
        yield order, replay(phases, batches, delays, order, updates)
