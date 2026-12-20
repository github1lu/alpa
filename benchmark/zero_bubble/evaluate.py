"""Compare Alpa 1F1B with a greedy split-backward pipeline simulation."""
import argparse
import csv
from functools import lru_cache
import importlib.util
import itertools
import math
from pathlib import Path


def baseline_orders(n, m, native=False):
    """Return per-mesh task order without enforcing global clock barriers."""
    if native:
        from alpa.pipeline_parallel.schedules import create_pipeline_schedule
        schedule = create_pipeline_schedule("1f1b", None, list(range(n)), {}, m)
        return [[("F" if stage < n else "BW", batch)
                 for task in column if task for batch, stage in [task]]
                for column in zip(*schedule.schedules)]

    orders = []
    for i in range(n):
        warmup = min(n - i - 1, m)
        order = [("F", b) for b in range(warmup)]
        for b in range(m - warmup):
            order.extend([("F", b + warmup), ("BW", b)])
        order.extend(("BW", b) for b in range(m - warmup, m))
        orders.append(order)
    return orders


def load_scheduler():
    # Load just the dependency-free planner without initializing Alpa/JAX.
    path = Path(__file__).resolve().parents[2] / "alpa/pipeline_parallel/zero_bubble.py"
    spec = importlib.util.spec_from_file_location("zero_bubble", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=16)
def integrated_orders(n, m):
    """Replay the compiler's FIFO order for a linear chain of stages."""
    count = 3 * n - 1
    deps = [[0] * count for _ in range(count)]
    for i in range(1, 2 * n - 1):
        deps[i][i - 1] = 1
    deps[-1][2 * n - 2] = 1  # Mesh zero consumes B1 directly.
    ticks = load_scheduler().schedule_tasks(n, m, deps, {})
    orders = [[] for _ in range(n)]
    for tick in ticks:
        for i, task in enumerate(tick):
            if task:
                batch, stage = task
                if stage < n:
                    op = "F"
                elif stage < 2 * n - 1:
                    op = "B"
                else:
                    op = "W" if i else "BW"
                orders[i].append((op, batch))
    return orders


def simulate(n, m, costs, transfer, split, native=False, match_peak=False,
             split_overhead=0., integrated=False):
    return simulate_stages([costs] * n, m, transfer, split, native, match_peak,
                           split_overhead, integrated)


def simulate_stages(stage_costs, m, transfer, split, native=False,
                    match_peak=False, split_overhead=0., integrated=False,
                    edge_transfers=None):
    """Replay F/B/W costs with optional directional delays in seconds.

    Each pair adds (forward, backward) delay across an adjacent boundary
    on top of the scalar transfer delay. Transfers do not reserve a resource.
    """
    n = len(stage_costs)
    if edge_transfers is None:
        edge_transfers = ((0., 0.),) * (n - 1)
    if (len(edge_transfers) != n - 1 or
            any(len(pair) != 2 or not all(math.isfinite(x) and x >= 0 for x in pair)
                for pair in edge_transfers)):
        raise ValueError("Expected a finite nonnegative delay pair for each edge")
    durations = [dict(F=f, B=b, W=w + split_overhead, BW=b + w)
                 for f, b, w in stage_costs]
    orders = None if split else baseline_orders(n, m, native)
    if split and integrated:
        orders = integrated_orders(n, m)
    free = [0.] * n
    done = {}
    counts = [dict.fromkeys(duration, 0) for duration in durations]
    trace = []
    peak = 0
    backward = "B" if split else "BW"
    total = sum(map(len, orders)) if orders else 3 * n * m
    for _ in range(total):
        candidates = []
        for i, count in enumerate(counts):
            if orders is None:
                tasks = [(op, count[op]) for op in ("B", "F", "W")]
            else:
                pos = sum(count.values())
                tasks = orders[i][pos:pos + 1]
            for priority, (op, batch) in enumerate(tasks):
                if (orders is None and match_peak and op == "F"
                        and count["F"] - count["W"] >= n):
                    continue
                if batch >= m:
                    continue
                ready = free[i]
                if op == "F" and i:
                    ready = max(ready, done.get((i-1, "F", batch), math.inf)
                                + transfer + edge_transfers[i - 1][0])
                elif op in ("B", "BW"):
                    ready = max(ready, done.get((i, "F", batch), math.inf))
                    if i < n-1:
                        ready = max(ready, done.get((i+1, backward, batch),
                                                    math.inf) + transfer + edge_transfers[i][1])
                elif op == "W":
                    ready = max(ready, done.get((i, "B", batch), math.inf))
                if math.isfinite(ready):
                    candidates.append((ready, priority, i, op, batch))
        if not candidates:
            raise RuntimeError("Incomplete or deadlocked pipeline schedule")
        start, _, i, op, batch = min(candidates)
        end = start + durations[i][op]
        free[i] = done[i, op, batch] = end
        counts[i][op] += 1
        peak = max(peak, counts[i]["F"] - counts[i]["W"] - counts[i]["BW"])
        trace.append((i, batch, op, start, end))
    elapsed = max(free)
    efficiency = sum(durations[i][op] for i, _, op, _, _ in trace) / (n * elapsed)
    return dict(time=elapsed, utilization=efficiency,
                bubble=max(0., 1 - efficiency), microbatches_per_unit=m / elapsed,
                peak_live_batches=peak), trace


def sizes(value):
    values = [int(x) for x in value.split(",")]
    if min(values) < 1:
        raise argparse.ArgumentTypeError("Expected positive integers")
    return list(dict.fromkeys(values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", type=sizes, default=[2, 4, 8])
    parser.add_argument("--microbatches", type=sizes, default=[4, 8, 16, 32])
    parser.add_argument("--costs", nargs=3, type=float, default=[1., 1., 1.],
                        metavar=("F", "B", "W"))
    parser.add_argument("--transfer", type=float, default=0.)
    parser.add_argument("--split-overhead", type=float, default=0.,
                        help="Extra time per deferred W task (simulation only)")
    parser.add_argument("--match-peak", action="store_true",
                        help="Cap live batches per stage at the baseline peak")
    parser.add_argument("--integrated-order", action="store_true",
                        help="Simulate the actual zero_bubble planner on a linear chain")
    parser.add_argument("--native", action="store_true",
                        help="Read baseline task order from installed Alpa")
    parser.add_argument("--output", type=Path, default=Path("results.csv"))
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    if (not all(math.isfinite(x) and x > 0 for x in args.costs)
            or not math.isfinite(args.transfer) or args.transfer < 0):
        parser.error("Use finite positive costs and nonnegative transfer time")
    if not math.isfinite(args.split_overhead) or args.split_overhead < 0:
        parser.error("Split overhead must be finite and nonnegative")
    if args.trace and args.trace.resolve() == args.output.resolve():
        parser.error("Trace and summary need separate paths")

    if args.integrated_order:
        if min(args.stages) < 2:
            parser.error("The integrated planner needs at least two stages")
        args.match_peak = True
    candidate = "zero_bubble" if args.integrated_order else "zero_bubble_greedy"
    rows, events = [], []
    print("Simulated    utilization      bubble      speedup   peak live")
    print("  PP   MB    1F1B     ZB   1F1B     ZB   vs 1F1B   1F1B   ZB")
    for n, m in itertools.product(args.stages, args.microbatches):
        for split, name in enumerate(("1f1b", candidate)):
            result, trace = simulate(n, m, args.costs, args.transfer,
                                     split, args.native, args.match_peak,
                                     args.split_overhead, args.integrated_order)
            if not split:
                base = result
            speedup = base["time"] / result["time"]
            rows.append(dict(stages=n, microbatches=m, schedule=name,
                             match_peak=args.match_peak,
                             split_overhead=args.split_overhead if split else 0.,
                             native_baseline=args.native, forward=args.costs[0],
                             input_grad=args.costs[1], weight_grad=args.costs[2],
                             transfer=args.transfer, **result, speedup=speedup))
            if args.trace:
                events.extend((n, m, name, *event) for event in trace)
        print(f"{n:4} {m:4}  {base['utilization']:6.1%} {result['utilization']:6.1%}"
              f" {base['bubble']:6.1%} {result['bubble']:6.1%} {speedup:7.3f}x"
              f" {base['peak_live_batches']:6} {result['peak_live_batches']:4}")
    for path, header, data in [
            (args.output, rows[0].keys(), (row.values() for row in rows)),
            (args.trace, ("stages", "microbatches", "schedule", "stage",
                          "batch", "op", "start", "end"), events)]:
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(header)
                writer.writerows(data)


if __name__ == "__main__":
    main()
