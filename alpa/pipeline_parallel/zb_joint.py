"""Dependency-only placement and task-order search for experimental ZeroBubble."""
from dataclasses import dataclass
import heapq
from itertools import chain
import math


class InvalidOrder(ValueError):
    """An order violates task identity, dependencies or the credit limit."""


class UnsupportedGraph(ValueError):
    """The prototype cannot represent the compiler graph."""


class NoFeasiblePair(ValueError):
    """Search did not admit a pair under the declared model and budget."""

    def __init__(self, message, *, termination=None, scored=0, over_cap=0, unmodeled=0):
        super().__init__(message)
        self.termination = termination
        self.scored = scored
        self.over_cap = over_cap
        self.unmodeled = unmodeled


@dataclass(frozen=True)
class Problem:
    placement: str
    batches: int
    phases: tuple
    stage_ids: tuple
    durations: dict
    parents: dict
    existing_order: tuple
    memory: object = None

    @property
    def depth(self):
        return len(self.phases)


@dataclass(frozen=True)
class Execution:
    time: float
    trace: dict
    parents: dict
    ticks: tuple


@dataclass(frozen=True)
class Score:
    placement: str
    order: tuple
    execution: Execution
    memory_status: str
    peaks: object


@dataclass(frozen=True)
class SearchResult:
    winner: object
    scores: tuple
    invalid: int
    over_cap_turns: int
    termination: str


def logical_memory_limits(caps, depth):
    limits = tuple(caps)
    if len(limits) != depth or any(type(value) is not int or value < 0 for value in limits):
        raise ValueError("Logical memory caps must be one nonnegative byte count per mesh")
    return limits


def execution_order(execution, depth):
    # Topological traversal preserves the total order on each compute mesh.
    return tuple(tuple(task for task in execution.trace if task[0] == mesh and task[1] != "U")
                 for mesh in range(depth))


def logical_memory_admission(caps, peaks_by_order, depth):
    """Require explicitly modeled per-mesh bytes when a caller supplies caps."""
    limits = logical_memory_limits(caps, depth)
    if peaks_by_order is None:
        raise ValueError("Logical memory caps require a peak table for each candidate")
    peaks_by_order = {order: tuple(row) for order, row in peaks_by_order.items()}
    if any(len(row) != depth or any(type(value) is not int or value < 0 for value in row)
           for row in peaks_by_order.values()):
        raise ValueError("Logical memory peaks must be one nonnegative byte count per mesh")

    def admission(execution):
        peaks = peaks_by_order.get(execution_order(execution, depth))
        if peaks is None:
            return "unmodeled", None
        fits = all(peak <= limit for peak, limit in zip(peaks, limits))
        return ("modeled_fit" if fits else "over_cap"), peaks

    return admission


def stage_labels(depth):
    return (tuple((i, "F") for i in range(depth)) +
            tuple((i, "B") for i in range(depth - 1, 0, -1)) +
            tuple((i, "W") for i in range(depth - 1, 0, -1)) +
            ((0, "BW"),))


def linear_dependency(depth):
    count = 3 * depth - 1
    deps = [[0] * count for _ in range(count)]
    for index in range(1, 2 * depth - 1):
        deps[index][index - 1] = 1
    deps[-1][2 * depth - 2] = 1
    return deps


def build_problem(placement, phases, batches, delays, schedule_tasks, *,
                  dependency=None, updates=(), memory=None):
    """Build one task graph from the compiler matrix or the linear replay model.

    Updates are (compiler stage ID, mesh, duration). Independent direction
    delays price adjacent activation and input-gradient edges as lags.
    """
    phases = tuple(tuple(row) for row in phases)
    labels = stage_labels(len(phases))
    depth = len(phases)
    count = len(labels)
    updates = tuple(sorted(updates))
    if (depth < 2 or batches < 1 or len(delays) != depth - 1 or
            any(len(row) != 3 for row in phases) or
            any(len(row) != 2 for row in delays) or
            any(not math.isfinite(x) or x < 0 for row in (*phases, *delays) for x in row)):
        raise UnsupportedGraph("Expected finite phase and directional-delay inputs")
    if ([entry[0] for entry in updates] != list(range(count, count + len(updates))) or
            len({entry[1] for entry in updates}) != len(updates) or
            any(not 0 <= mesh < depth or not math.isfinite(value) or value < 0
                for _, mesh, value in updates)):
        raise UnsupportedGraph("Expected at most one independent update per mesh")
    if dependency is None:
        dependency = linear_dependency(depth)
        for row in dependency:
            row.extend([0] * len(updates))
        dependency.extend([[0] * (count + len(updates)) for _ in updates])
    size = count + len(updates)
    if len(dependency) != size or any(len(row) != size for row in dependency):
        raise UnsupportedGraph("Dependency matrix does not match split stages")
    labels += tuple((mesh, "U") for _, mesh, _ in updates)
    durations, parents = {}, {}
    for stage, (mesh, phase) in enumerate(labels):
        if phase == "U":
            node = mesh, phase, batches - 1
            if any(dependency[stage][count:]):
                raise UnsupportedGraph("Dependent update stages are unsupported")
            durations[node] = updates[stage - count][2]
            parents[node] = {task: 0 for task in durations if task[1] != "U"}
            continue
        if any(dependency[stage][count:]):
            raise UnsupportedGraph("Compute stage depends on an update")
        same_batch = {}
        for parent, edge in enumerate(dependency[stage][:count]):
            if not edge:
                continue
            src, source_phase = labels[parent]
            if src == mesh:
                lag = 0
            elif src + 1 == mesh and source_phase == "F" and phase in ("F", "B", "W"):
                # A split backward may directly read the incoming activation.
                lag = delays[src][0]
            elif src == mesh + 1 and source_phase == "B" and phase in ("B", "BW", "W"):
                # A split weight task can read the same incoming gradient as
                # local B. The lag describes availability, with no link booking.
                lag = delays[mesh][1]
            else:
                raise UnsupportedGraph(f"Unsupported cross-mesh producer edge {src}:{source_phase} -> {mesh}:{phase}")
            same_batch[labels[parent]] = lag
        if phase != "F":
            same_batch[mesh, "F"] = 0
        if phase == "W":
            same_batch[mesh, "B"] = 0
        costs = dict(zip(("F", "B", "W"), phases[mesh]))
        costs["BW"] = costs["B"] + costs["W"]
        for batch in range(batches):
            node = mesh, phase, batch
            durations[node] = costs[phase]
            parents[node] = {(i, op, batch): lag for (i, op), lag in same_batch.items()}
            if batch:
                parents[node][mesh, phase, batch - 1] = 0
    try:
        rows = schedule_tasks(depth, batches, dependency,
                              {stage: mesh for stage, mesh, _ in updates})
    except ValueError as exc:
        raise UnsupportedGraph(str(exc)) from exc
    order = tuple(tuple((*labels[task[1]], task[0]) for row in rows
                        if (task := row[mesh]) is not None and task[1] < count)
                  for mesh in range(depth))
    problem = Problem(placement, batches, phases, labels, durations, parents, order, memory)
    try:
        evaluate(problem, order)
    except InvalidOrder as exc:
        raise UnsupportedGraph("Existing ZeroBubble order is illegal on this graph") from exc
    return problem


def evaluate(problem, order, *, materialize_ticks=False):
    """Validate an order and replay the augmented graph by earliest start."""
    if len(order) != problem.depth:
        raise InvalidOrder("Wrong number of mesh orders")
    parents = {task: dict(deps) for task, deps in problem.parents.items()}
    seen = set()
    for mesh, tasks in enumerate(order):
        credit = 0
        previous = None
        for task in tasks:
            if (task not in parents or task[0] != mesh or task[1] == "U" or
                    task in seen):
                raise InvalidOrder("Unexpected, repeated or misplaced task")
            seen.add(task)
            if task[1] == "F":
                credit += 1
            elif task[1] in ("W", "BW"):
                credit -= 1
            if not 0 <= credit <= problem.depth:
                raise InvalidOrder("ZeroBubble forward credit exceeded")
            if previous is not None:
                parents[task][previous] = 0
            previous = task
    if seen != {t for t in parents if t[1] != "U"}:
        raise InvalidOrder("Missing compute tasks")

    children = {task: [] for task in parents}
    for task, deps in parents.items():
        for parent in deps:
            children[parent].append(task)
    remaining = {task: len(deps) for task, deps in parents.items()}
    ready = sorted(task for task in remaining if remaining[task] == 0)
    trace, levels = {}, {}
    while ready:
        task = heapq.heappop(ready)
        start = max((trace[p][1] + lag for p, lag in parents[task].items()), default=0)
        trace[task] = start, start + problem.durations[task]
        if materialize_ticks:
            levels[task] = max((levels[p] + 1 for p in parents[task]), default=0)
        for child in children[task]:
            remaining[child] -= 1
            if remaining[child] == 0:
                heapq.heappush(ready, child)
    if len(trace) != len(parents):
        raise InvalidOrder("Local order conflicts with producers or FIFO accumulation")

    ticks = []
    if materialize_ticks:
        ids = {label: index for index, label in enumerate(problem.stage_ids)}
        ticks = [[None] * problem.depth for _ in range(max(levels.values()) + 1)]
        for (mesh, phase, batch), level in levels.items():
            ticks[level][mesh] = batch, ids[mesh, phase]
    return Execution(max(end for _, end in trace.values()), trace, parents,
                     tuple(tuple(row) for row in ticks))


def w_moves(order):
    for i, tasks in enumerate(order):
        for src, task in enumerate(tasks):
            if task[1] != "W":
                continue
            rest = tasks[:src] + tasks[src + 1:]
            for dst in range(len(tasks)):
                if src != dst:
                    candidate = rest[:dst] + (task,) + rest[dst:]
                    previous = next((t for t in reversed(candidate[:dst]) if t[1] == "W"), None)
                    following = next((t for t in candidate[dst + 1:] if t[1] == "W"), None)
                    if ((previous is None or previous[2] < task[2]) and
                            (following is None or task[2] < following[2])):
                        yield order[:i] + (candidate,) + order[i + 1:]


def adjacent_non_w(order):
    for mesh, tasks in enumerate(order):
        for index, (left, right) in enumerate(zip(tasks, tasks[1:])):
            if left[1] != right[1] and "W" not in (left[1], right[1]):
                swapped = tasks[:index] + (right, left) + tasks[index + 2:]
                yield order[:mesh] + (swapped,) + order[mesh + 1:]


def expanded_moves(order):
    return chain(adjacent_non_w(order), w_moves(order))


def backward_first(problem):
    """Construct one FIFO schedule by draining a batch at a time."""
    phase_priority = {"W": 0, "BW": 0, "B": 1, "F": 2}
    remaining = {task for task in problem.parents if task[1] != "U"}
    done = set()
    credit = [0] * problem.depth
    queues = [[] for _ in credit]
    while remaining:
        ready = [task for task in remaining if problem.parents[task].keys() <= done and
                 (task[1] != "F" or credit[task[0]] == 0)]
        if not ready:
            return None
        mesh, phase, batch = min(ready, key=lambda task: (phase_priority[task[1]],
                                                        task[2], task[0], task[1]))
        task = mesh, phase, batch
        credit[mesh] += {"F": 1, "B": 0, "W": -1, "BW": -1}[phase]
        queues[mesh].append(task)
        done.add(task)
        remaining.remove(task)
    return tuple(tuple(queue) for queue in queues)


def search(problems, adjacency, seeds, *, budget=64, change_placement=True,
           change_order=True, expand_over_cap=True, initial_orders=None,
           placement_quota=0, over_cap_key=None, reserve_missing_until=0,
           additional_orders=None, order_moves=None):
    """Bound legal scores; alternate feasible and over-cap frontier turns."""
    if not seeds or budget < len(set(seeds)):
        raise ValueError("Budget must cover the seed placements")
    order_moves = w_moves if order_moves is None else order_moves
    initial_orders = {} if initial_orders is None else initial_orders
    if type(placement_quota) is not int or placement_quota < 0:
        raise ValueError("Placement quota must be a nonnegative integer")
    additional_orders = {} if additional_orders is None else additional_orders
    if type(reserve_missing_until) is not int or not 0 <= reserve_missing_until <= budget:
        raise ValueError("Missing-cut reservation must be within the score budget")
    pending = {}
    per_placement = {}
    admitted_placements = set()
    seen = set()
    scored = []
    invalid = 0
    over_cap_turns = 0

    def moves(score):
        if change_placement:
            for name in adjacency[score.placement]:
                yield name, problems[name].existing_order
        if change_order:
            for order in order_moves(score.order):
                yield score.placement, order

    def visit(name, order):
        nonlocal invalid
        if (name, order) in seen:
            return False
        seen.add((name, order))
        problem = problems[name]
        try:
            execution = evaluate(problem, order)
        except InvalidOrder:
            invalid += 1
            return False
        status, peaks = ("unvalidated", None) if problem.memory is None else problem.memory(execution)
        score = Score(name, order, execution, status, peaks)
        scored.append(score)
        per_placement[name] = per_placement.get(name, 0) + 1
        inadmissible = status in ("over_cap", "unmodeled")
        priority = over_cap_key(score) if inadmissible and over_cap_key is not None else 0
        rank = priority, execution.time, name, order
        if not inadmissible:
            admitted_placements.add(name)
        if not inadmissible or expand_over_cap:
            owner = name if placement_quota or reserve_missing_until else ""
            heap = pending.setdefault((owner, inadmissible), [])
            heapq.heappush(heap, (rank, iter(moves(score))))
        return True

    for name in dict.fromkeys(seeds):
        visit(name, initial_orders.get(name, problems[name].existing_order))
    for name in dict.fromkeys(seeds):
        if len(scored) == budget:
            break
        if name in additional_orders:
            visit(name, additional_orders[name])
    next_turn = 0
    while len(scored) < budget:
        ready = [key for key, heap in pending.items() if heap]
        if not ready:
            break
        missing = []
        if admitted_placements and len(scored) < reserve_missing_until:
            missing = [key for key in ready if key[0] not in admitted_placements]
        if missing:
            ready = missing
        elif placement_quota:
            under_quota = {name for name, _ in ready if name in seeds and
                           per_placement[name] < placement_quota}
            if under_quota:
                owner = min(under_quota, key=lambda name: (per_placement[name], name))
                ready = [key for key in ready if key[0] == owner]
        queue_key = min(ready, key=lambda key: (key[1] != next_turn, pending[key][0][0]))
        heap = pending[queue_key]
        rank, cursor = heapq.heappop(heap)
        for name, order in cursor:
            if visit(name, order):
                heapq.heappush(heap, (rank, cursor))
                over_cap_turns += queue_key[1]
                next_turn = 1 - queue_key[1]
                break
    winner = min((s for s in scored if s.memory_status not in ("over_cap", "unmodeled")),
                 key=lambda s: (s.execution.time, s.placement, s.order), default=None)
    # At the exact score ceiling we have not proved that the remaining
    # generators are empty. An exhausted frontier is a stronger claim.
    termination = "score_budget" if len(scored) == budget else "frontier_exhausted"
    return SearchResult(winner, tuple(scored), invalid, over_cap_turns, termination)


def select_compiler_pair(problems, budget, *, low_memory_caps=None):
    """Select among a bounded list of already prepared compiler candidates."""
    if not problems:
        raise UnsupportedGraph("No candidate has a supported ZeroBubble graph")
    options = {}
    if low_memory_caps is not None:
        def deficit(score):
            if score.peaks is None:
                return math.inf
            return sum(max(peak - cap, 0) for peak, cap in zip(score.peaks, low_memory_caps))

        additional_orders = {}
        for name, problem in problems.items():
            order = backward_first(problem)
            if order is not None:
                additional_orders[name] = order
        options = dict(placement_quota=8, over_cap_key=deficit,
                       additional_orders=additional_orders, order_moves=expanded_moves)
    result = search(problems, {name: () for name in problems}, tuple(sorted(problems)),
                    budget=budget, change_placement=False, **options)
    if result.winner is None:
        reason_counts = {status: sum(score.memory_status == status for score in result.scores)
                         for status in ("over_cap", "unmodeled")}
        raise NoFeasiblePair(
            f"No admissible placement and order ({result.termination}; "
            f"{len(result.scores)} scored, {reason_counts['over_cap']} over cap, "
            f"{reason_counts['unmodeled']} unmodeled)",
            termination=result.termination, scored=len(result.scores), **reason_counts)
    return result.winner
