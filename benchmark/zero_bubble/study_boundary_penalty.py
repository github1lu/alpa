"""Bounded CPU study of a layout-dependent DP penalty on synthetic workloads."""
import argparse
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from random import Random
from statistics import mean, median
from time import process_time

from compare_zb_cost_models import dp, models
from evaluate import simulate_stages

REFERENCE = models.CostModel("split_bubble", 1., .5)


@dataclass
class Case:
    name: str
    scenario: str
    groups: int
    depth: int
    batches: int
    candidates: list
    estimated: dict
    reference: dict


def make_case(name, seed, scenario, depth, batches):
    rng = Random(seed)
    groups = 3 * depth
    layer_phases = [tuple(rng.uniform(.0006, .002) for _ in range(3)) for _ in range(groups)]
    candidates = []
    for start in range(groups):
        for end in range(start + 1, min(groups, start + 5) + 1):
            # Two sharding candidates on each two-GPU stage. Draw local
            # efficiencies independently of the generated endpoint costs.
            for config in (0, 1):
                f, b, w = (sum(values) * rng.uniform(.78, 1.22)
                           for values in zip(*layer_phases[start:end]))
                if start == 0:
                    b, w = 0., b + w
                limit = depth - 1 - max(0, end - start - 3)
                candidates.append(dp.Candidate(start, end, 0, config, 2, limit, f, b, w))

    estimated, reference = {}, {}
    for cut in range(1, groups):
        local = tuple(rng.uniform(.00003, .0004) for _ in (0, 1))
        conversion = tuple(rng.uniform(.0008, .003) for _ in (0, 1))
        for src in (0, 1):
            for dst in (0, 1):
                key = cut, src, dst
                guess = tuple(x + (y if src != dst else 0.)
                              for x, y in zip(local, conversion))
                estimated[key] = guess
                if scenario == "aligned":
                    reference[key] = tuple(x * rng.uniform(.75, 1.25) for x in guess)
                elif scenario == "noisy":
                    reference[key] = tuple(x * rng.uniform(.20, 2.25) for x in guess)
                elif scenario == "uniform":
                    reference[key] = (.0002, .0002)
                elif scenario == "reversed":
                    # Deliberately wrong compatibility assumptions.
                    reference[key] = tuple(x + (y if src == dst else 0.)
                                           for x, y in zip(local, conversion))
                else:
                    raise ValueError(scenario)
    return Case(name, scenario, groups, depth, batches, candidates, estimated, reference)


def summarize(results):
    values = [row["improvement_pct"] for row in results]
    return dict(cases=len(values), mean_improvement_pct=mean(values),
                median_improvement_pct=median(values),
                wins=sum(x > 1e-8 for x in values), losses=sum(x < -1e-8 for x in values),
                distinct_from_baseline=sum(row["changed_plan"] for row in results),
                median_search_cpu_seconds=median(row["search_cpu_seconds"] for row in results))


def solve_case(case, weight):
    def boundary(left, right):
        forward, backward = case.estimated[left.end, left.config, right.config]
        return weight * case.batches * (forward + backward) / (case.depth - 1)

    started = process_time()
    _, plan = models.solve(case.candidates, case.groups, 2 * case.depth, case.batches,
                           REFERENCE, boundary_penalty=boundary if weight else None)
    elapsed = process_time() - started
    if plan is None:
        raise ValueError(f"No feasible plan for {case.name}")
    return plan, replay(case, plan, case.reference), elapsed


def replay(case, plan, oracle):
    edges = [oracle[a.end, a.config, b.config] for a, b in zip(plan, plan[1:])]
    metrics, _ = simulate_stages([s[-3:] for s in plan], case.batches, 0., True,
                                integrated=True, edge_transfers=edges)
    return metrics["time"]


def paired_stress(weight):
    """Keep both chosen placements fixed as the reference edges are perturbed."""
    results = []
    for i, depth in enumerate((4, 6, 8, 10) * 3):
        case = make_case(f"paired-{i}", 88191 + i, "aligned", depth, (8, 16, 32)[i % 3])
        old, _, _ = solve_case(case, 0.)
        new, _, cpu = solve_case(case, weight)
        for mismatch in (0., .25, .5, .75, 1.):
            oracle = {
                key: tuple((1 - mismatch) * a + mismatch * b for a, b in zip(
                    values, case.reference[key[0], key[1], 1 - key[2]]))
                for key, values in case.reference.items()}
            baseline = replay(case, old, oracle)
            challenger = replay(case, new, oracle)
            results.append(dict(name=case.name, depth=depth, microbatches=case.batches,
                                mismatch=mismatch, baseline_seconds=baseline, seconds=challenger,
                                improvement_pct=100 * (1 - challenger / baseline),
                                candidate_path=[list(s[:4]) for s in new],
                                baseline_path=[list(s[:4]) for s in old],
                                changed_plan=old != new, search_cpu_seconds=cpu))
    return dict(seed_base=88191, cases=results, by_mismatch={
        mismatch: summarize([r for r in results if r["mismatch"] == mismatch])
        for mismatch in (0., .25, .5, .75, 1.)})


def run():
    train = [make_case(f"train-{i}", 6221 + i, "aligned" if i % 3 else "noisy",
                       4 + i % 3, (4, 8, 16)[i % 3]) for i in range(12)]
    holdout = [make_case(f"holdout-{scenario}-{i}", 29117 + 100 * j + i, scenario,
                         (4, 5, 6, 8)[i % 4], (8, 16, 32)[i % 3])
               for j, scenario in enumerate(("aligned", "noisy", "uniform", "reversed"))
               for i in range(8)]
    by_name = {case.name: case for case in train + holdout}

    @lru_cache(None)
    def solve(name, weight):
        return solve_case(by_name[name], weight)

    def differences(cases, weight):
        rows = []
        for case in cases:
            old, baseline, _ = solve(case.name, 0.)
            plan, elapsed_time, cpu = solve(case.name, weight)
            rows.append(dict(name=case.name, scenario=case.scenario, depth=case.depth,
                             microbatches=case.batches, baseline_seconds=baseline,
                             seconds=elapsed_time, improvement_pct=100 * (1 - elapsed_time / baseline),
                             baseline_path=[list(s[:4]) for s in old],
                             candidate_path=[list(s[:4]) for s in plan],
                             search_cpu_seconds=cpu, changed_plan=plan != old))
        return rows

    @lru_cache(None)
    def tune(weight):
        rows = differences(train, weight)
        return summarize(rows), rows

    coarse = (0., .125, .25, .5, 1., 2.)
    winner = max(coarse, key=lambda x: tune(x)[0]["mean_improvement_pct"])
    trace = list(coarse)
    # Each round proposes at most two neighbors, with at most four rounds.
    for step in (.25, .125, .0625, .03125):
        neighbors = [winner]
        for candidate in (winner - step, winner + step):
            if 0 <= candidate <= 2:
                neighbors.append(candidate)
                if candidate not in trace:
                    trace.append(candidate)
        winner = max(neighbors, key=lambda x: tune(x)[0]["mean_improvement_pct"])

    validation = differences(holdout, winner)
    return dict(coarse=coarse, total_proposals=len(trace), selected_weight=winner,
                train_seed_base=6221, heldout_seed_base=29117,
                training=[dict(weight=w, summary=tune(w)[0], cases=tune(w)[1]) for w in trace],
                heldout_summary=summarize(validation),
                heldout_by_scenario={scenario: summarize([x for x in validation if x["scenario"] == scenario])
                                     for scenario in ("aligned", "noisy", "uniform", "reversed")},
                heldout=validation, paired_stress=paired_stress(winner))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    started = process_time()
    result = run()
    result["study_cpu_seconds"] = process_time() - started
    args.output.write_text(json.dumps(result, indent=2) + "\n")
