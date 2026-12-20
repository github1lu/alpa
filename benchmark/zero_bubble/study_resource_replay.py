"""Fixed-input validation of explicit transfer resource contention."""
import argparse
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import mean

from evaluate import simulate_stages

SEED = 146389


def cases(seed=SEED):
    rng = Random(seed)
    for depth, i in product((2, 4, 8, 16), range(32)):
        batches = (4, 8, 16, 32)[i % 4]
        costs = [tuple(rng.randrange(3, 19) / 10000 for _ in range(3)) for _ in range(depth)]
        f, b, w = costs[0]
        costs[0] = f, 0., b + w
        magnitude = (0, 4, 10, 22)[i // 4 % 4]
        delays = [(rng.randrange(magnitude+1) / 10000, rng.randrange(magnitude+1) / 10000)
                  for _ in range(depth-1)]
        yield f"{depth}-{i}", costs, batches, delays


def baseline():
    rows = []
    for case, costs, batches, delays in cases():
        output, _ = simulate_stages(costs, batches, 0., True, integrated=True, edge_transfers=delays)
        rows.append(dict(case=case, depth=len(costs), microbatches=batches, costs=costs,
                         edge_delays=delays, baseline_seconds=output["time"]))
    return dict(seed=SEED, cases=rows)


def study(previous):
    from resource_replay import link_tasks, schedule

    rows = []
    for case in previous["cases"]:
        costs, batches, edges = case["costs"], case["microbatches"], case["edge_delays"]
        depth = len(costs)
        tasks = link_tasks(costs, batches, edges)
        unreserved = max(end for _, end in schedule(tasks).values())
        assert abs(unreserved - case["baseline_seconds"]) < 1e-9, case
        results = {}
        for policy, resources in (
                ("unreserved", None),
                ("per_direction", [(f"{i}-f", f"{i}-b") for i in range(depth-1)]),
                ("per_edge_shared", [(str(i), str(i)) for i in range(depth-1)]),
                ("all_edges_shared", [("fabric", "fabric")] * (depth-1))):
            tasks = link_tasks(costs, batches, edges, resources)
            trace = schedule(tasks)
            elapsed = max(end for _, end in trace.values())
            last_finish = {}
            for key, (start, end) in trace.items():
                task = tasks[key]
                assert all(trace[parent][1] <= start + 1e-12 for parent in task.parents)
                if task.resource is not None:
                    assert last_finish.get(task.resource, 0.) <= start + 1e-12
                    last_finish[task.resource] = end
            assert elapsed >= unreserved - 1e-9, (case, policy)
            results[policy] = elapsed
        rows.append(dict(case=case["case"], depth=depth, microbatches=batches, **results))
    return dict(seed=previous["seed"], cases=rows,
                summary={policy: dict(
                    mean_over_unreserved_pct=mean(100*(r[policy]/r["unreserved"]-1) for r in rows),
                    max_over_unreserved_pct=max(100*(r[policy]/r["unreserved"]-1) for r in rows),
                    slowed_by_at_least_five_pct=sum(r[policy] >= r["unreserved"]*1.05 for r in rows))
                    for policy in ("per_direction", "per_edge_shared", "all_edges_shared")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compare", type=Path)
    args = p.parse_args()
    print(json.dumps(study(json.loads(args.compare.read_text())) if args.compare else baseline(),
                     indent=2))
