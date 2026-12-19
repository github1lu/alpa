"""Evaluate frozen cached-study settings on independently seeded CPU workloads."""
import argparse
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import mean

from compare_zb_cost_models import dp, models
from evaluate import simulate_stages
from placement_pool import enumerate_plans


def cases(seed):
    rng = Random(seed)
    for workload in range(8):
        layers = [tuple(rng.randint(1, 9) for _ in range(3)) for _ in range(8)]
        for depth, batches, memory in product((2, 3, 4), (8, 16), (12, 20)):
            candidates = []
            for start in range(len(layers)):
                for end in range(start + 1, len(layers) + 1):
                    f, b, w = map(sum, zip(*layers[start:end]))
                    limit = memory // (end - start) - 1
                    if start == 0:
                        w, b = w + b, 0
                    candidates.append(dp.Candidate(
                        start, end, 0, 0, 1, limit, f / 1000, b / 1000, w / 1000))
            yield workload, layers, depth, batches, memory, candidates


def simulate(plan, batches, transfer):
    metrics, _ = simulate_stages([s[-3:] for s in plan], batches, transfer, True,
                                 integrated=True)
    return metrics["time"]


def validate(tuning, seed):
    frozen = {name: models.CostModel(**entry["model"])
              for name, entry in tuning["analytical"].items()}
    primary = ("bubble", "split_bubble", "critical_sum", "critical_peak", "critical_combined")
    generators = (*primary, *tuning["promoted"])
    best_name = min(primary, key=lambda name: tuning["analytical"][name]["replay_seconds"])
    rows = []
    for workload, layers, depth, batches, memory, candidates in cases(seed):
        pool = [plan for plan in enumerate_plans(candidates, len(layers), depth) if len(plan) == depth]
        original = min(pool, key=lambda plan: sum(s.f + s.b + s.w for s in plan)
                       + (batches - 1) * max(s.f + s.b + s.w for s in plan))
        chosen = {}
        for name, model in frozen.items():
            _, plan = models.solve(candidates, len(layers), depth, batches, model)
            chosen[name] = plan

        def rerank(order):
            candidate_pool = list(dict.fromkeys([original, *order]))[:3]
            return min(candidate_pool, key=lambda plan: simulate(plan, batches, 0.))

        def rank(name):
            ordered = sorted(pool, key=lambda plan: frozen[name].score(plan, batches))
            return [chosen[name], *ordered]

        chosen["same_family_top3"] = rerank(rank(best_name))
        cross = [rank(name) for name in generators]
        chosen["cross_family_top3"] = rerank(plan for row in zip(*cross) for plan in row)

        for transfer in (0., .0005, .002):
            baseline = simulate(original, batches, transfer)
            results = {}
            for name, plan in chosen.items():
                measured = simulate(plan, batches, transfer)
                results[name] = dict(cuts=[s.end for s in plan[:-1]], simulated_seconds=measured,
                                     improvement_pct=100 * (1 - measured / baseline))
            rows.append(dict(workload=workload, layer_units=layers, depth=depth,
                             batches=batches, memory_units=memory, transfer_seconds=transfer,
                             original_cuts=[s.end for s in original[:-1]],
                             original_seconds=baseline, results=results))
    aggregate = {}
    for transfer in (0., .0005, .002):
        at_transfer = [r for r in rows if r["transfer_seconds"] == transfer]
        aggregate[transfer] = {}
        for name in rows[0]["results"]:
            values = [r["results"][name]["improvement_pct"] for r in at_transfer]
            aggregate[transfer][name] = dict(
                cases=len(values), mean_improvement_pct=mean(values),
                wins=sum(x > 1e-9 for x in values), regressions=sum(x < -1e-9 for x in values))
    return dict(seed=seed, settings={name: asdict(model) for name, model in frozen.items()},
                same_family_generator=best_name, aggregate=aggregate, cases=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tuning", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = validate(json.loads(args.tuning.read_text()), 26121902)
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
