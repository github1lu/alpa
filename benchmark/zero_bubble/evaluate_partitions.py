"""Score Alpa's standard partition under the integrated Zero Bubble schedule."""
import argparse
import csv
import itertools
import math
from pathlib import Path

from evaluate import simulate_stages, sizes


# Synthetic F, input-gradient and weight-gradient costs in layer order.
PROFILES = {
    "uniform": [(1, 1, 1)] * 12,
    "heavy_ends": [(4, 3, 2)] + [(1, 1, 1)] * 10 + [(2, 3, 4)],
    "skewed": [(6, 6, 6), (3, 2, 5), (5, 6, 1), (1, 4, 6)],
    "mixed": [(1, 2, 1), (2, 1, 4), (1, 3, 1), (1, 1, 2)] * 3,
}


def stage_costs(layers, cuts):
    bounds = (0,) + cuts + (len(layers),)
    return [tuple(map(math.fsum, zip(*layers[start:end])))
            for start, end in zip(bounds, bounds[1:])]


def native_plan(layers, stages, batches):
    """Call this checkout's auto-stage DP with one device/config per stage."""
    import numpy as np
    from alpa.pipeline_parallel.stage_construction import training_dp

    n = len(layers)
    costs = np.full((n, n, 1, 1), np.inf, dtype=np.float32)
    for start in range(n):
        for end in range(start + 1, n + 1):
            costs[start, end - 1, 0, 0] = math.fsum(
                itertools.chain.from_iterable(layers[start:end]))
    limits = np.full(costs.shape, stages - 1, dtype=np.int32)
    predicted, plan = training_dp(n, stages, batches, [(1, 1)], 1, costs, limits)
    if not plan:
        raise ValueError("Alpa found no plan. Check cost scale and stage count.")
    return tuple(int(span[1]) for span, _, _ in plan[:-1]), float(predicted)


def evaluate(layers, stages, batches, transfer=0., split_overhead=0., native=False):
    """Exhaustively compare contiguous partitions for a fixed pipeline depth."""
    if not 2 <= stages <= len(layers) or batches < 1:
        raise ValueError("Need positive batches and 2 <= stages <= layer count")
    if any(len(row) != 3 or not all(math.isfinite(x) and x > 0 for x in row)
           for row in layers):
        raise ValueError("Each layer needs three positive finite F,B,W costs")
    if not all(math.isfinite(x) and x >= 0 for x in (transfer, split_overhead)):
        raise ValueError("Transfer and split overhead must be finite and nonnegative")

    def replay(costs, split):
        return simulate_stages(costs, batches, transfer, split, native=native,
                               integrated=True, split_overhead=split_overhead)[0]

    if native:
        chosen, predicted = native_plan(layers, stages, batches)

    # For additive layers, sum(stage times) is invariant. Alpa's objective
    # thus minimizes the maximum stage time. Its DP tries larger cuts first.
    best = best_peak = best_at_min_peak = math.inf
    count = 0
    for cuts in itertools.combinations(range(1, len(layers)), stages - 1):
        count += 1
        costs = stage_costs(layers, cuts)
        elapsed = replay(costs, True)["time"]
        if elapsed < best:
            optimal, best = cuts, elapsed
        peak = max(map(math.fsum, costs))
        if peak < best_peak:
            best_peak, best_at_min_peak = peak, elapsed
        if peak == best_peak:
            best_at_min_peak = min(best_at_min_peak, elapsed)
            if not native:
                chosen = cuts

    if not native:
        total = math.fsum(itertools.chain.from_iterable(layers))
        predicted = total + (batches - 1) * best_peak
    selected = stage_costs(layers, chosen)
    baseline = replay(selected, False)
    zb = replay(selected, True)
    actual = zb["time"]
    return dict(stages=stages, microbatches=batches, partitions=count,
                best_zb_at_min_peak=best_at_min_peak,
                planner="training_dp" if native else "alpa_objective",
                transfer=transfer, split_overhead=split_overhead,
                alpa_cuts=chosen, best_zb_cuts=optimal,
                alpa_prediction=predicted, time_1f1b=baseline["time"],
                time_zb=actual, best_zb_time=best,
                zb_bubble=zb["bubble"], zb_peak_live=zb["peak_live_batches"],
                speedup_vs_1f1b=baseline["time"] / actual,
                zb_throughput_fraction=best / actual,
                zb_latency_gap_pct=100 * (actual / best - 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=Path, help="CSV with F,B,W header")
    parser.add_argument("--stages", type=sizes, default=[2, 3, 4])
    parser.add_argument("--microbatches", type=sizes, default=[4, 16])
    parser.add_argument("--transfer", type=float, default=0.)
    parser.add_argument("--split-overhead", type=float, default=0.)
    parser.add_argument("--native", action="store_true",
                        help="Use Alpa training_dp and native 1F1B task order")
    parser.add_argument("--output", type=Path, default=Path("partitions.csv"))
    args = parser.parse_args()
    profiles = PROFILES
    try:
        if args.layers:
            if args.output.resolve() == args.layers.resolve():
                parser.error("Use different paths for layer costs and results")
            with args.layers.open(newline="") as stream:
                reader = csv.reader(stream)
                if next(reader, None) != ["F", "B", "W"]:
                    parser.error("Expected a CSV header of F,B,W")
                profiles = {args.layers.name: [tuple(map(float, r)) for r in reader]}
        rows = []
        print("Simulation       PP   MB   1F1B     ZB  best ZB   speedup  latency gap")
        for name, n, m in itertools.product(profiles, args.stages, args.microbatches):
            row = evaluate(profiles[name], n, m, args.transfer,
                           args.split_overhead, args.native)
            rows.append(dict(profile=name, **row))
            print(f"{name:16} {n:2} {m:4} {row['time_1f1b']:6g} {row['time_zb']:6g}"
                  f" {row['best_zb_time']:8g} {row['speedup_vs_1f1b']:8.3f}x"
                  f" {row['zb_latency_gap_pct']:10.2f}%")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
