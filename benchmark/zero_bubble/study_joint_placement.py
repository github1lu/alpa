"""Archived and synthetic four-arm CPU study for the joint ZeroBubble optimizer."""
import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random

from causal_memory import Storage, peak_bound
from evaluate import load_scheduler, simulate_stages
from memory_ledger import Event, replay
from placement_pool import enumerate_pool
from profiled_hill_climb import neighbors
from study_bounded_placement import perturb
from zb_joint_reference import enumerate_pairs, replay as reference
from compare_zb_cost_models import dp, load_module

joint = load_module("zb_joint")
scheduler = load_scheduler()


def model(placement, phases, batches, delay, *, tail=(), memory=None):
    count = 3 * len(phases) - 1
    return joint.build_problem(placement, phases, batches, delay, scheduler.schedule_tasks,
                               updates=tuple((count + i, i, v) for i, v in enumerate(tail)),
                               memory=memory)


def w_memory(bytes_per_batch, cap):
    """Explicit intervals on mesh one, freed at W completion."""
    def admission(execution):
        common = [(task, end) for task, (_, end) in execution.trace.items()
                  if task[:2] == (1, "W")]
        intervals = [(execution.trace[(1, "F", task[2])][0], end, task[2])
                     for task, end in common]
        events = [(start, 1, batch, Event(start, "1", "allocate", str(batch),
                                        size=bytes_per_batch))
                  for start, _, batch in intervals]
        events.extend((end, 0, batch, Event(end, "1", "release", str(batch)))
                      for _, end, batch in intervals)
        # For this fixture every interval has positive length. Releases at the
        # beginning of the next interval make that storage reusable immediately.
        assert all(start < end for start, end, _ in intervals)
        peak = replay(event for _, _, _, event in sorted(events))["devices"]["1"]["peak_bytes"]
        sweep = max(sum(bytes_per_batch for a, b, _ in intervals if a <= t < b)
                    for t, _, _ in intervals)
        assert peak == sweep
        parents = {}
        for task, deps in execution.parents.items():
            parents[task, "start"] = {(p, "end") for p in deps}
            parents[task, "end"] = {(task, "start")}
        storage = [Storage("1", bytes_per_batch, ((1, "F", batch), "start"),
                           ((1, "W", batch), "end")) for _, _, batch in intervals]
        bound = peak_bound(parents, storage)["1"][0]
        assert peak <= bound
        return ("over_cap" if peak > cap else "modeled_fit"), dict(peak=peak, bound=bound)
    return admission


def check_fixtures():
    cases = [
        ("A", ((10, 0, 1), (1, 1, 6)), 35, 29),
        ("B", ((5, 0, 1), (2, 2, 8)), 31, 30),
        ("three", ((3, 0, 2), (2, 0, 3), (1, 3, 2)), None, None),
    ]
    for name, phases, expected_default, expected_best in cases:
        delays = ((0, 0),) * (len(phases) - 1)
        tail = (1,) * len(phases)
        problem = model(name, phases, 2, delays, tail=tail)
        existing = joint.evaluate(problem, problem.existing_order).time
        best = None
        count = Counter()
        for order, expected in enumerate_pairs(phases, 2, delays, tail):
            try:
                actual = joint.evaluate(problem, order).time
            except joint.InvalidOrder:
                actual = None
            assert actual == expected, (name, order, actual, expected)
            count["legal" if actual is not None else "illegal"] += 1
            if actual is not None:
                best = actual if best is None else min(best, actual)
        heuristic = joint.search({name: problem}, {name: ()}, (name,)).winner
        assert existing == reference(phases, 2, delays, problem.existing_order, tail)
        if expected_default is not None:
            assert (existing, best) == (expected_default, expected_best)
        print(json.dumps(dict(fixture=name, existing=existing, exact=best,
                              heuristic=heuristic.execution.time, counts=count)))
    phases = ((1, 0, 10), (1, 1, 9))
    admission = w_memory(8, 8)
    problem = model("memory", phases, 2, ((0, 0),), tail=(1, 1), memory=admission)
    existing = joint.evaluate(problem, problem.existing_order)
    result = joint.search({"memory": problem}, {"memory": ()}, ("memory",))
    winner = result.winner
    assert (existing.time, admission(existing)[1]["peak"]) == (24, 16)
    assert (winner.execution.time, winner.peaks["peak"]) == (25, 8)
    assert result.over_cap_turns >= 1
    print(json.dumps(dict(fixture="memory", existing=existing.time,
                          existing_bytes=admission(existing)[1], feasible=winner.execution.time,
                          feasible_bytes=winner.peaks, order=winner.order,
                          over_cap_turns=result.over_cap_turns)))
    names = ("A", "B")
    pair = {name: model(name, phases, 2, ((0, 0),), tail=(1, 1))
            for name, phases, _, _ in cases[:2]}
    cross = {name: tuple(other for other in names if other != name) for name in names}
    placement = joint.search(pair, cross, names, change_order=False).winner
    combined = joint.search(pair, cross, names).winner
    assert (placement.placement, combined.placement) == ("B", "A")
    print(json.dumps(dict(fixture="rank_reversal", fixed=placement.placement,
                          joint=combined.placement, order=combined.order)))


class ArchivedProblems(dict):
    def __init__(self, plans, delay):
        super().__init__()
        self.plans = plans
        self.delay = delay

    def __missing__(self, name):
        phases = self.plans[name]["phase_seconds"]
        delays = ((self.delay, self.delay),) * (len(phases) - 1)
        problem = self[name] = model(name, phases, 4, delays)
        current, _ = simulate_stages(phases, 4, self.delay, True, integrated=True)
        actual = joint.evaluate(problem, problem.existing_order).time
        assert abs(actual - current["time"]) < 1e-12
        return problem


def four_arms(problems, adjacency, original, direct, searched, *, balanced=False):
    arms = {}
    for label, seeds, placement, order, budget in (
            ("original", (original,), False, False, 1),
            ("placement_only", (original, direct), True, False, 64),
            ("order_only", (original,), False, True, 64),
            ("joint", (original, direct, searched), True, True, 64)):
        result = joint.search(problems, adjacency, seeds, budget=budget,
                              change_placement=placement, change_order=order)
        winner = result.winner
        rejected = sum(score.memory_status == "over_cap" for score in result.scores)
        arms[label] = dict(placement=winner.placement, makespan=winner.execution.time,
                           order=winner.order, scores=len(result.scores),
                           invalid=result.invalid, rejected=rejected,
                           memory=winner.memory_status, peaks=winner.peaks,
                           over_cap_turns=result.over_cap_turns,
                           placement_scores=Counter(score.placement for score in result.scores))
    if balanced:
        names = tuple(dict.fromkeys((original, searched)))
        results = [joint.search(problems, adjacency, (name,), budget=64 // len(names),
                                change_placement=False) for name in names]
        winner = min((result.winner for result in results),
                     key=lambda score: (score.execution.time, score.placement, score.order))
        arms["balanced_pair"] = dict(placement=winner.placement, makespan=winner.execution.time,
                                     scores=sum(len(result.scores) for result in results),
                                     placement_scores={n: len(r.scores) for n, r in zip(names, results)})
    return arms


def archived(snapshot_path, placement_log, *, balanced=False):
    snapshot = json.loads(snapshot_path.read_text())
    initial = enumerate_pool(snapshot)["plans"]
    ids = {rec["stages"]: key for key, rec in initial.items()}
    configs = list(map(len, snapshot["configs"]))
    adjacency = {key: tuple(sorted(ids[n] for n in neighbors(rec["stages"], configs, 1)
                                   if n in ids))
                 for key, rec in initial.items()}
    for line in placement_log.read_text().splitlines():
        row = json.loads(line)
        stressed = perturb(snapshot, *row["window"], row["direction"])
        pool = enumerate_pool(stressed)["plans"]
        problems = ArchivedProblems(pool, row["delay_ms"] / 1000)
        arms = four_arms(problems, adjacency, row["original"]["id"], row["direct"]["id"],
                         row["selected"]["id"], balanced=balanced)
        assert abs(arms["placement_only"]["makespan"] * 1000 - row["selected"]["ms"]) < 1e-9
        print(json.dumps(dict(kind="archive", case=row["window"], direction=row["direction"],
                              delay_ms=row["delay_ms"], units="seconds", arms=arms)), flush=True)


def synthetic(seed, *, balanced=False):
    for case in range(24):
        rng = Random(seed + case)
        depth = (4, 6)[case % 2]
        batches = (4, 8)[case // 2 % 2]
        delays = tuple((rng.randrange(1, 5), rng.randrange(1, 5))
                       if case // 4 % 2 else (0, 0) for _ in range(depth - 1))
        tail = tuple(rng.randrange(1, 5) for _ in range(depth))
        groups = [tuple(rng.randrange(1, 9) for _ in range(3)) for _ in range(2 * depth)]
        names = [f"p{i:02}" for i in range(depth + 1)]
        problems, adjacency, cuts_by_name = {}, {}, {}
        for i, name in enumerate(names):
            cuts = list(range(0, 2 * depth + 1, 2))
            if 0 < i < depth:
                cuts[i] += (-1, 1)[(i + case) % 2]
            cuts_by_name[name] = cuts
            phases = [tuple(sum(g[j] for g in groups[a:b]) for j in range(3))
                      for a, b in zip(cuts, cuts[1:])]
            if i == depth:
                phases[-1] = tuple(max(1, v - 1) for v in phases[-1])
            problems[name] = model(name, phases, batches, delays, tail=tail)
            adjacency[name] = tuple(n for n in names if n != name and (i == 0 or n == names[0]))
        def bubble(name):
            phases = problems[name].phases
            return dp.objective(tuple(dp.Candidate(0, 0, 0, 0, 1, depth, *p)
                                      for p in phases), batches, .5, .5)

        direct = min(names, key=lambda n: (bubble(n), n))
        fixed = joint.search(problems, adjacency, (names[0], direct), change_order=False)
        arms = four_arms(problems, adjacency, names[0], direct, fixed.winner.placement,
                         balanced=balanced)
        print(json.dumps(dict(kind="synthetic", case=case, seed=seed + case, depth=depth,
                              batches=batches, delays=delays, tail=tail, units="ticks",
                              cuts=cuts_by_name, phases={n: p.phases for n,p in problems.items()},
                              arms=arms)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", action="store_true")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--placement-log", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--balanced", action="store_true")
    args = parser.parse_args()
    if args.fixtures:
        check_fixtures()
    if args.snapshot:
        archived(args.snapshot, args.placement_log, balanced=args.balanced)
    if args.seed is not None:
        synthetic(args.seed, balanced=args.balanced)


if __name__ == "__main__":
    main()
