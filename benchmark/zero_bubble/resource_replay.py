"""Dependency replay with optional serial link resources on CPU."""
from collections import defaultdict
from dataclasses import dataclass
import heapq
import math

from evaluate import integrated_orders


@dataclass(frozen=True)
class Task:
    duration: float
    parents: tuple
    resource: tuple = None


def schedule(tasks):
    """Assign fixed-order tasks by earliest start, breaking ties by task ID.

    Link tags model independent serial resources. The caller supplies any
    per-mesh dependencies and determines which links share a resource.
    Integer durations use exact integer timestamps throughout.
    """
    children = defaultdict(list)
    left, release = {}, {}
    waiting = []
    for key, task in tasks.items():
        left[key] = len(task.parents)
        release[key] = 0
        if not task.parents:
            heapq.heappush(waiting, (0, key))
        for parent in task.parents:
            if parent not in tasks:
                raise ValueError(f"Missing parent {parent}")
            children[parent].append(key)
    busy_until = {}
    timeline = {}
    while waiting:
        candidate_start, key = heapq.heappop(waiting)
        task = tasks[key]
        available = busy_until.get(task.resource, 0)
        if candidate_start < available:
            heapq.heappush(waiting, (available, key))
            continue
        end = candidate_start + task.duration
        timeline[key] = (candidate_start, end)
        if task.resource is not None:
            busy_until[task.resource] = end
        for dependent in children[key]:
            release[dependent] = max(release[dependent], end)
            left[dependent] -= 1
            if left[dependent] == 0:
                heapq.heappush(waiting, (release[dependent], dependent))
    if len(timeline) != len(tasks):
        raise RuntimeError("Incomplete task graph, possibly cyclic")
    return timeline


def link_tasks(stage_costs, batches, delays, resources=None):
    depth = len(stage_costs)
    if depth < 2 or batches < 1:
        raise ValueError("Expected at least two stages and one microbatch")
    if len(delays) != depth-1 or any(len(pair) != 2 for pair in delays):
        raise ValueError("Expected a forward/backward delay pair for each boundary")
    if any(not math.isfinite(x) or x < 0 for pair in (*delays, *stage_costs) for x in pair):
        raise ValueError("Expected finite nonnegative durations")
    if resources is None:
        resources = ((None, None),) * (depth-1)
    if len(resources) != depth-1 or any(len(pair) != 2 for pair in resources):
        raise ValueError("Expected a forward/backward resource pair for each boundary")

    tasks = {}

    def transfer(edge, direction, batch, source):
        duration = delays[edge][direction]
        if duration == 0:
            return source
        group = resources[edge][direction]
        key = ("link", edge, direction, batch)
        tasks[key] = Task(duration, (source,), ("link", group) if group is not None else None)
        return key

    for i, order in enumerate(integrated_orders(depth, batches)):
        f, b, w = stage_costs[i]
        durations = {"F": f, "B": b, "W": w, "BW": b+w}
        previous = None
        for phase, batch in order:
            parents = [] if previous is None else [previous]
            if phase == "F" and i:
                parents.append(transfer(i-1, 0, batch, ("compute", i-1, "F", batch)))
            elif phase in ("B", "BW"):
                parents.append(("compute", i, "F", batch))
                if i < depth-1:
                    parents.append(transfer(i, 1, batch, ("compute", i+1, "B", batch)))
            elif phase == "W":
                parents.append(("compute", i, "B", batch))
            key = ("compute", i, phase, batch)
            tasks[key] = Task(durations[phase], tuple(dict.fromkeys(parents)), ("mesh", i))
            previous = key
    return tasks


def replay_links(stage_costs, batches, delays, resources=None):
    tasks = link_tasks(stage_costs, batches, delays, resources)
    timeline = schedule(tasks)
    return max(end for _, end in timeline.values()), timeline
