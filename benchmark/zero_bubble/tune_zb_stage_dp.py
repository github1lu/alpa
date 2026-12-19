"""Hill-climb the ZeroBubble DP coefficients using a measured Alpa cache."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys
from time import monotonic

from evaluate import simulate_stages
from profiled_hill_climb import Stage, read_profiles, stage_option

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from alpa.pipeline_parallel.zb_stage_dp import candidates_from_profiles, solve


def run(args):
    placement = json.loads(args.baseline.read_text())
    shapes, configs, overall, limits, phases = read_profiles(args.baseline.parent, placement)
    candidates = candidates_from_profiles(shapes, overall, limits, phases)
    options = placement["stage_option"]
    original = tuple(
        Stage(layers[0], layers[-1] + 1, mesh, configs[mesh].index((logical, sharding)))
        for layers, physical, logical, sharding in zip(
            options["forward_stage_layer_ids"], options["submesh_physical_shapes"],
            options["submesh_logical_shapes"], options["submesh_autosharding_option_dicts"])
        for mesh in [shapes.index(physical)])
    batches = placement["microbatches"]
    measured = {Stage(c.start, c.end, c.mesh, c.config): c for c in candidates}
    args.output.mkdir(parents=True, exist_ok=False)
    plans = {original: "original"}

    @lru_cache(None)
    def replay(plan):
        if len(plan) < 2 or any(stage not in measured for stage in plan):
            return None
        costs = [tuple(measured[stage][-3:]) for stage in plan]
        metrics, _ = simulate_stages(costs, batches, args.transfer, True, integrated=True)
        return dict(predicted_seconds=metrics["time"], phase_seconds=costs,
                    bubble_fraction=metrics["bubble"], peak_live_batches=metrics["peak_live_batches"])

    baseline = replay(original)
    rows = []

    @lru_cache(None)
    def evaluate(alpha, weight):
        started = monotonic()
        cost, solution = solve(candidates, overall.shape[0], 4, batches, alpha, weight)
        dp_seconds = monotonic() - started
        if solution is None:
            rows.append(dict(alpha=alpha, weight=weight, status="no_feasible_plan",
                             dp_seconds=dp_seconds))
            return float("inf")
        plan = tuple(Stage(stage.start, stage.end, stage.mesh, stage.config)
                     for stage in solution)
        metrics = replay(plan)
        if plan not in plans:
            identifier = f"dp-{len(plans):02}"
            plans[plan] = identifier
            directory = args.output / identifier
            directory.mkdir()
            result = dict(placement, stage_option=stage_option(plan, shapes, configs),
                          selection="zb_bubble_dp", alpha=alpha, weight=weight)
            (directory / args.baseline.name).write_text(json.dumps(result, indent=2))
        reduction = (None if baseline is None else
                     100 * (1 - metrics["predicted_seconds"] / baseline["predicted_seconds"]))
        rows.append(dict(alpha=alpha, weight=weight, status="ok", placement=plans[plan],
                         dp_seconds=dp_seconds, objective_seconds=cost,
                         simulated_reduction_pct=reduction, **metrics))
        return metrics["predicted_seconds"]

    seeds = [(0., 0.), (0., 1.), (1., 1.), (2., 1.), (2., 4.), (3., 4.)]
    best = min(seeds, key=lambda pair: evaluate(*pair))
    for alpha_step, weight_step in ((1., 2.), (.5, 1.), (.25, .5)):
        while True:
            a, w = best
            neighbors = [(a + da, w + dw) for da, dw in (
                (-alpha_step, 0), (alpha_step, 0), (0, -weight_step), (0, weight_step))
                         if 0 <= a + da <= 3 and 0 <= w + dw <= 4]
            selected = min([best, *neighbors], key=lambda pair: evaluate(*pair))
            if selected == best:
                break
            best = selected
    ranking = sorted(
        ((replay(plan)["predicted_seconds"], identifier) for plan, identifier in plans.items()
         if replay(plan) is not None), key=lambda entry: entry[0])
    report = dict(baseline=str(args.baseline), original=baseline, profile_candidates=len(candidates),
                  microbatches=batches, transfer_seconds=args.transfer, best_parameters=best,
                  ranking=ranking, trials=rows)
    (args.output / "tuning.json").write_text(json.dumps(report, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--transfer", type=float, default=0.)
    args = parser.parse_args()
    if not 0 <= args.transfer < float("inf"):
        parser.error("--transfer must be finite and nonnegative")
    run(args)


if __name__ == "__main__":
    main()
