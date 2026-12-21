"""Validate causal storage envelopes on exhaustive and pipeline event DAGs."""
from collections import defaultdict
from itertools import product
import json
from random import Random
from statistics import mean

from causal_memory import Storage, peak_bound
from resource_replay import link_tasks, schedule

SEED = 52081
MIB = 1024**2


def sum_live(prefix, storage, device):
    return sum(item.size for item in storage if item.device == device
               and item.allocate in prefix and item.release not in prefix)


def small_oracles():
    rng = Random(SEED)
    rows = []
    for i in range(128):
        n = rng.randrange(6, 12)
        deps = {j: {p for p in range(j) if rng.random() < .17} for j in range(n)}
        storage = []
        for _ in range(rng.randrange(8, 20)):
            end = rng.randrange(1, n)
            start = rng.randrange(end)
            deps[end].add(start)
            storage.append(Storage(str(rng.randrange(3)), rng.randrange(1, 80), start, end))
        expected = defaultdict(int)
        for state in range(1 << n):
            prefix = {p for p in range(n) if state & (1 << p)}
            if any(not deps[p] <= prefix for p in prefix):
                continue
            for device in {s.device for s in storage}:
                expected[device] = max(expected[device], sum_live(prefix, storage, device))
        result = peak_bound(deps, storage)
        for device, (peak, witness) in result.items():
            assert peak == expected[device] == sum_live(witness, storage, device)
            assert all(deps[p] <= witness for p in witness)
        rows.append(dict(case=i, nodes=n, allocations=len(storage), bounds=dict(expected)))
    return rows


def pipeline_inputs(depth, batches):
    costs = [(11+i%5, 4+i%7, 7+i%8) for i in range(depth)]
    f, b, w = costs[0]
    costs[0] = f, 0, b+w
    delays = [(8+i%7, 5+i%11) for i in range(depth-1)]
    tasks = link_tasks(costs, batches, delays, [("shared", "shared")]*(depth-1))
    timeline = schedule(tasks)
    parents = {}
    storage = []
    for key, task in tasks.items():
        start, finish = (key, 0), (key, 1)
        parents[start] = {(parent, 1) for parent in task.parents}
        parents[finish] = {start}
        kind, i, phase, batch = key
        if kind == "compute":
            storage.append(Storage(str(i), (4+i%3)*MIB, start, finish))
            if phase == "F":
                back = "B" if i else "BW"
                weight = "W" if i else "BW"
                storage.extend((Storage(str(i), (11+i%5)*MIB, start, (("compute", i, back, batch), 1)),
                                Storage(str(i), (7+i%3)*MIB, start, (("compute", i, weight, batch), 1))))
            elif phase == "B":
                storage.append(Storage(str(i), (6+i%9)*MIB, start, (("compute", i, "W", batch), 1)))
        else:
            src, dst = (i, i+1) if phase == 0 else (i+1, i)
            consumer = "F" if phase == 0 else ("B" if dst else "BW")
            storage.extend((Storage(str(src), 16*MIB, (task.parents[0], 1), finish),
                            Storage(str(dst), 16*MIB, start, (("compute", dst, consumer, batch), 1))))

    locked = {node: set(deps) for node, deps in parents.items()}
    prior = None
    for key in timeline:
        if key[0] == "link":
            if prior is not None:
                locked[key, 0].add((prior, 1))
            prior = key
    order = {key: i for i, key in enumerate(timeline)}
    given = sorted(parents, key=lambda event: (timeline[event[0]][event[1]],
                                                order[event[0]], event[1]))
    return parents, locked, storage, given


def pipeline_graph(depth, batches, memory_query=peak_bound):
    parents, locked, storage, given = pipeline_inputs(depth, batches)
    ready = set()
    high_water = defaultdict(int)
    current = defaultdict(int)
    changes = defaultdict(list)
    for item in storage:
        changes[item.allocate].append((item.device, item.size))
        changes[item.release].append((item.device, -item.size))
    for node in given:
        assert locked[node] <= ready
        ready.add(node)
        # Model simultaneous storage changes as one frontier event.
        for device, difference in changes[node]:
            current[device] += difference
        for device in {d for d, _ in changes[node]}:
            high_water[device] = max(high_water[device], current[device])

    relaxed_peaks = memory_query(parents, storage)
    locked_peaks = memory_query(locked, storage)
    naive = {d: sum(s.size for s in storage if s.device == d) for d in high_water}
    rows = []
    for device in high_water:
        relaxed, witness = relaxed_peaks[device]
        bound = locked_peaks[device][0]
        assert sum_live(witness, storage, device) == relaxed
        assert high_water[device] <= bound <= relaxed <= naive[device]
        rows.append(dict(device=device, trace_mib=high_water[device] / MIB,
                         locked_mib=bound / MIB, causal_mib=relaxed / MIB,
                         all_allocations_mib=naive[device] / MIB))
    return dict(depth=depth, batches=batches, events=len(parents), per_device=rows)


if __name__ == "__main__":
    small = small_oracles()
    large = [pipeline_graph(depth, batches)
             for depth, batches in product((4, 8, 16, 32), (4, 8, 16))]
    devices = [row for case in large for row in case["per_device"]]
    print(json.dumps(dict(seed=SEED, small=small, large=large,
                          device_checks=len(devices),
                          mean_causal_fraction_of_sum=mean(
                              row["causal_mib"]/row["all_allocations_mib"] for row in devices)),
                     indent=2))
