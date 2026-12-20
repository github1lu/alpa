"""Check a local split-memory budget inside the stage-construction DP."""
import json
from functools import lru_cache
from itertools import product
from random import Random
from statistics import mean

from compare_zb_cost_models import dp, models
from evaluate import integrated_orders, simulate_stages
from placement_pool import enumerate_plans
from replay_memory import StageMemory, replay_memory

SEED = 19473
REFERENCE = models.CostModel("split_bubble", 1., .5)


@lru_cache(None)
def local_peak(profile, depth, index, batches):
    # A mesh runs its tasks in FIFO order. With no shared transfers or
    # async scratch this synthetic memory model depends on order, not gaps.
    order = integrated_orders(depth, batches)[index]
    trace = [(0, batch, phase, start, start + 1)
             for start, (phase, batch) in enumerate(order)]
    return replay_memory(trace, [profile])["0"]["peak_bytes"]


def make_candidates(rng, groups, devices):
    candidates, profiles = [], {}
    for first in range(groups):
        for last in range(first + 1, min(groups, first + 4) + 1):
            span = last - first
            for size, config in product((1, 2), (0, 1)):
                f, b, w = (rng.uniform(1, 3) * span / size / 1000 for _ in range(3))
                if first == 0:
                    b, w = 0., b + w
                stage = dp.Candidate(first, last, size - 1, config, size,
                                     devices - 1 - int(span >= 4), f, b, w)
                candidates.append(stage)
                base = span * (180 + 18 * config) // size
                profile = StageMemory(base, span * rng.randint(14, 44) // size,
                                      span * rng.randint(12, 31) // size,
                                      span * rng.randint(6, 30) // size,
                                      span * 8, span * 14, span * 8, span * 20)
                profiles[stage] = profile
    return candidates, profiles


def whole_trace_peak(plan, profiles, batches):
    costs = [stage[-3:] for stage in plan]
    metrics, trace = simulate_stages(costs, batches, .00025, True, integrated=True)
    by_device = replay_memory(trace, [profiles[stage] for stage in plan])
    return metrics["time"], [by_device[str(i)]["peak_bytes"] for i in range(len(plan))]


def study():
    rng = Random(SEED)
    rows = []
    for case, (groups, devices, batches) in enumerate(product((5, 7), (3, 4), (3, 6, 12))):
        candidates, profiles = make_candidates(rng, groups, devices)
        plans = [plan for plan in enumerate_plans(candidates, groups, devices) if len(plan) >= 2]
        # Cache full-trace outputs once, independently of the predicate.
        end_to_end = {}
        for plan in plans:
            seconds, peaks = whole_trace_peak(plan, profiles, batches)
            locals_ = [local_peak(profiles[stage], len(plan), i, batches)
                       for i, stage in enumerate(plan)]
            assert peaks == locals_, (case, plan, peaks, locals_)
            end_to_end[plan] = seconds, max(peaks)
        _, baseline = models.solve(candidates, groups, devices, batches, REFERENCE)
        for limit in (280, 540, 820):
            feasible = [plan for plan in plans if end_to_end[plan][1] <= limit]

            def allowed(stage, depth, index):
                return local_peak(profiles[stage], depth, index, batches) <= limit

            objective, plan = models.solve(candidates, groups, devices, batches, REFERENCE,
                                           stage_allowed=allowed)
            expected = min((REFERENCE.score(p, batches) for p in feasible), default=None)
            if expected is None:
                assert plan is None
            else:
                assert plan in feasible and abs(expected - objective) <= 1e-12
            rows.append(dict(case=case, groups=groups, devices=devices, batches=batches,
                             budget=limit, full_pool=len(plans), feasible=len(feasible),
                             baseline_peak=end_to_end[baseline][1],
                             baseline_seconds=end_to_end[baseline][0],
                             capped_peak=end_to_end[plan][1] if plan else None,
                             capped_seconds=end_to_end[plan][0] if plan else None,
                             changed=plan != baseline))
    ratios = [r["capped_seconds"] / r["baseline_seconds"] - 1 for r in rows
              if r["capped_seconds"] is not None]
    return dict(seed=SEED, checks=len(rows), rows=rows, unique_cases=len(rows)//3,
                infeasible=sum(r["capped_peak"] is None for r in rows),
                baseline_over_budget=sum(r["baseline_peak"] > r["budget"] for r in rows),
                corrected_admissions=sum(r["baseline_peak"] > r["budget"] and r["capped_peak"] is not None
                                         for r in rows),
                mean_capped_replay_change_pct=100*mean(ratios))


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
