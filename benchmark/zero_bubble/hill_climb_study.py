"""Compare hill-climbing neighborhoods and surrogates on synthetic profiles."""
import argparse
import json
from functools import lru_cache
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from time import monotonic

from evaluate import simulate_stages
from evaluate_partitions import PROFILES, evaluate, stage_costs
from profiled_hill_climb import Stage, climb, exhaustive


def surrogate_scores(costs, batches):
    totals = [sum(stage) for stage in costs]
    critical = [f + b for f, b, _ in costs]
    bottleneck = batches * max(totals)
    n = len(costs)
    yield "alpa", sum(totals) + (batches - 1) * max(totals)
    for alpha, weight in product((0., 1., 2., 3.), (.25, 1., 4.)):
        penalty = sum(max(0., f + b - alpha * w) for f, b, w in costs)
        yield f"bubble_a{alpha}_w{weight}", bottleneck + weight * (n - 1) / n * penalty
    yield "critical_path", bottleneck + sum(critical) + max(critical)
    imbalance = sum(abs(f0 - f1) + abs(b0 - b1)
                    for (f0, b0, _), (f1, b1, _) in zip(costs, costs[1:]))
    yield "fb_imbalance", bottleneck + imbalance
    position = sum((n - i - 1) / n * max(0., f + b - 2 * w)
                   for i, (f, b, w) in enumerate(costs))
    yield "position_bubble", bottleneck + position
    chain = bound = 0.
    for i in range(n - 1, -1, -1):
        f, b, w = costs[i]
        retain = min(batches, n - i)
        idle = max(0., f + chain - retain * f)
        bound = max(f + bound, batches * totals[i] + idle)
        chain += f + b
    yield "suffix_bound", bound


def run_case(layers, stages, batches, transfer, split):
    started = monotonic()
    baseline = evaluate(layers, stages, batches, transfer)
    cuts = (0, *baseline["alpa_cuts"], len(layers))
    start = tuple(Stage(a, b, 0, 0) for a, b in zip(cuts, cuts[1:]))

    def costs(plan):
        return stage_costs(layers, tuple(stage.end for stage in plan[:-1]))

    @lru_cache(None)
    def score(plan):
        metrics, _ = simulate_stages(costs(plan), batches, transfer, True,
                                     integrated=True)
        return metrics["time"]

    plans = list(exhaustive(start, [1]))
    rows = {}
    for radius in (1, 2):
        before = score.cache_info().misses
        path = climb(start, score, [1], radius)
        rows[f"hill_radius_{radius}"] = dict(
            cuts=[stage.end for stage in path[-1][:-1]], time=score(path[-1]),
            moves=len(path) - 1, new_replays=score.cache_info().misses - before)
    surrogate_rankings = {}
    for plan in plans:
        for label, estimate in surrogate_scores(costs(plan), batches):
            surrogate_rankings.setdefault(label, []).append((estimate, plan))
    for label, ranking in surrogate_rankings.items():
        # Break ties consistently with the starting Alpa objective.
        ranked = sorted(ranking, key=lambda pair: pair[0])
        chosen = start if label == "alpa" else ranked[0][1]
        rows[label] = dict(cuts=[s.end for s in chosen[:-1]], time=score(chosen))
    for k in (1, 3, 5, 10, 20):
        # Interleave the objectives and deduplicate before schedule replay.
        rankings = [sorted(ranking, key=lambda pair: pair[0])
                    for ranking in surrogate_rankings.values()]
        diverse = list(dict.fromkeys(
            plan for rank in zip(*rankings) for _, plan in rank))
        candidates = list(dict.fromkeys([start, *diverse]))[:k]
        selected = min(candidates, key=score)
        rows[f"rerank_{k}"] = dict(cuts=[s.end for s in selected[:-1]],
                                  time=score(selected), candidates=len(candidates))
    optimal = min(map(score, plans))
    for row in rows.values():
        row["reduction_pct"] = 100 * (1 - row["time"] / score(start))
    return dict(split=split, stages=stages, microbatches=batches, transfer=transfer,
                partitions=len(plans), time_1f1b=baseline["time_1f1b"],
                optimal_time=optimal, results=rows, elapsed_seconds=monotonic() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rng = Random(2601219)
    held_out = {f"seeded_{i}": [tuple(rng.randint(1, 8) for _ in range(3))
                               for _ in range(12)] for i in range(6)}
    cases = []
    for split, profiles in (("tuning", PROFILES), ("held_out", held_out)):
        for (name, layers), stages, batches, transfer in product(
                profiles.items(), (2, 3, 4), (4, 8, 16), (0., 1.)):
            case = run_case(layers, stages, batches, transfer, split)
            cases.append(dict(profile=name, **case))
    names = cases[0]["results"]
    tuning = [case for case in cases if case["split"] == "tuning"]
    bubbles = [name for name in names if name.startswith("bubble_")]
    tuned_bubble = max(bubbles, key=lambda name: mean(
        case["results"][name]["reduction_pct"] for case in tuning))
    methods = [name for name in names if name not in bubbles or name == tuned_bubble]
    aggregate = {}
    for split in ("tuning", "held_out"):
        results = [case["results"] for case in cases if case["split"] == split]
        aggregate[split] = {
            name: dict(cases=len(results), mean_reduction_pct=mean(
                row[name]["reduction_pct"] for row in results),
                wins=sum(row[name]["reduction_pct"] > 1e-9 for row in results),
                regressions=sum(row[name]["reduction_pct"] < -1e-9 for row in results))
            for name in methods}
    args.output.write_text(json.dumps(dict(
        tuning_profiles=PROFILES, held_out_profiles=held_out,
        tuned_bubble=tuned_bubble, aggregate=aggregate, cases=cases), separators=(",", ":")) + "\n")
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
