"""Tune the ZeroBubble objective on synthetic profiles with a held-out split."""
import argparse
from functools import lru_cache
import importlib.util
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import mean
from time import monotonic

from evaluate import simulate_stages
from evaluate_partitions import PROFILES

path = Path(__file__).resolve().parents[2] / "alpa/pipeline_parallel/zb_stage_dp.py"
spec = importlib.util.spec_from_file_location("zb_stage_dp", path)
dp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dp)


def workload(profile, stages, batches, transfer, memory):
    # One GPU per stage and a synthetic limit on outstanding activation work.
    # An interval's footprint grows with the layers it carries.
    n = len(profile)
    candidates = [
        dp.Candidate(start, end, 0, 0, 1, max(-1, memory // (end - start) - 1),
                     *map(sum, zip(*profile[start:end])))
        for start in range(n) for end in range(n, start, -1)]
    candidates = [s for s in candidates if s.limit >= 0]
    combined = [s._replace(f=s.f + s.b + s.w, b=0, w=0) for s in candidates]
    # The depth is fixed here, so this parameterization exactly reduces the
    # bottleneck DP to Alpa's sum(L) + (m-1)*max(L) objective.
    _, plan = dp.solve(combined, n, stages, batches - 1, 0., stages / (stages - 1))
    if plan is None:
        return None
    by_span = {(s.start, s.end): s for s in candidates}
    original = tuple(by_span[s.start, s.end] for s in plan)
    baseline = simulate_stages([s[-3:] for s in original], batches, transfer, True,
                               integrated=True)[0]["time"]
    return candidates, original, baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rng = Random(608724)
    heldout = {f"seeded_{i}": [tuple(rng.randint(1, 9) for _ in range(3))
                               for _ in range(8)] for i in range(6)}
    cases = {}
    infeasible = []
    for split, profiles in (("tuning", PROFILES), ("held_out", heldout)):
        for (name, layers), stages, batches, (transfer, memory) in product(
                profiles.items(), (2, 3, 4), (4, 8, 16), ((0., 20), (1., 12))):
            label = name, stages, batches, transfer, memory
            setup = workload(layers, stages, batches, transfer, memory)
            if setup is None:
                infeasible.append(dict(split=split, config=label))
            else:
                cases.setdefault(split, []).append((label, setup))
    trials = []

    def evaluate(split, alpha, weight):
        reports = []
        for label, (candidates, original, baseline) in cases[split]:
            name, stages, batches, transfer, memory = label
            started = monotonic()
            cost, plan = dp.solve(candidates, original[-1].end, stages, batches,
                                  alpha, weight)
            dp_seconds = monotonic() - started
            metrics, _ = simulate_stages([s[-3:] for s in plan], batches, transfer,
                                         True, integrated=True)
            reports.append(dict(profile=name, stages=stages, microbatches=batches,
                                memory_budget_units=memory, transfer_units=transfer,
                                baseline_time=baseline, time=metrics["time"],
                                objective=cost, dp_seconds=dp_seconds,
                                original_cuts=[s.end for s in original[:-1]],
                                selected_cuts=[s.end for s in plan[:-1]],
                                reduction_pct=100 * (1 - metrics["time"] / baseline)))
        reductions = [r["reduction_pct"] for r in reports]
        report = dict(split=split, alpha=alpha, weight=weight, results=reports,
                      mean_reduction_pct=mean(reductions),
                      wins=sum(x > 1e-9 for x in reductions),
                      regressions=sum(x < -1e-9 for x in reductions))
        trials.append(report)
        return report

    @lru_cache(None)
    def score(alpha, weight):
        return -evaluate("tuning", alpha, weight)["mean_reduction_pct"]

    best = dp.tune_parameters(score)
    final = evaluate("held_out", *best)
    args.output.write_text(json.dumps(dict(
        best_parameters=best, trials=trials, infeasible=infeasible,
        tuning_profiles=PROFILES, held_out_profiles=heldout), separators=(",", ":")) + "\n")
    print(dict(best_parameters=best, tuning_trials=len(trials) - 1,
               tuning_mean_reduction_pct=-score(*best), held_out_cases=len(final["results"]),
               held_out_mean_reduction_pct=final["mean_reduction_pct"],
               held_out_wins=final["wins"], held_out_regressions=final["regressions"],
               infeasible=len(infeasible)))


if __name__ == "__main__":
    main()
