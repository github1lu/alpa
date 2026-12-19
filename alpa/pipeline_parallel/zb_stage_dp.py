"""Bottleneck-enumeration DP for a stage-additive ZeroBubble objective."""
from collections import namedtuple
from functools import lru_cache
import math

Candidate = namedtuple("Candidate", "start end mesh config devices limit f b w")


def candidates_from_profiles(shapes, overall, limits, phases):
    """Keep entries with both an original memory bound and a split profile."""
    n, _, _, config_count = overall.shape
    candidates = []
    for start in range(n):
        for end in range(n, start, -1):
            for mesh, shape in enumerate(shapes):
                for config in range(config_count):
                    index = start, end - 1, mesh, config
                    limit = int(limits[index])
                    costs = tuple(float(table[index]) for table in phases)
                    if (limit >= 0 and math.isfinite(overall[index]) and
                            all(math.isfinite(x) and x >= 0 for x in costs)):
                        candidates.append(Candidate(
                            start, end, mesh, config, math.prod(shape), limit, *costs))
    return candidates


def objective(plan, batches, alpha, weight):
    penalty = sum(max(0., stage.f + stage.b - alpha * stage.w) for stage in plan)
    stages = len(plan)
    return (batches * max(stage.f + stage.b + stage.w for stage in plan)
            + weight * (stages - 1) / stages * penalty)


def solve(candidates, layers, devices, batches, alpha, weight):
    """Return the minimum objective and feasible plan over two or more stages."""
    if not all(math.isfinite(x) and x >= 0 for x in (alpha, weight)):
        raise ValueError("Bubble coefficients must be finite and nonnegative")
    by_start = [[] for _ in range(layers)]
    bottlenecks = set()
    for stage in candidates:
        total = stage.f + stage.b + stage.w
        penalty = max(0., stage.f + stage.b - alpha * stage.w)
        by_start[stage.start].append((stage, total, penalty))
        bottlenecks.add(total)

    best_cost, best_plan = math.inf, None
    for ceiling in sorted(bottlenecks):
        if batches * ceiling >= best_cost:
            break

        @lru_cache(None)
        def suffix(start, remaining, stages):
            if stages == 0:
                return (0., ()) if start == layers and remaining == 0 else (math.inf, ())
            if remaining < stages or layers - start < stages:
                return math.inf, ()
            cost, plan = math.inf, ()
            for stage, total, penalty in by_start[start]:
                if total > ceiling or stage.devices > remaining or stage.limit < stages - 1:
                    continue
                child_cost, child_plan = suffix(
                    stage.end, remaining - stage.devices, stages - 1)
                value = (penalty if weight else 0.) + child_cost
                if value < cost:
                    cost, plan = value, (stage,) + child_plan
            return cost, plan

        for stages in range(2, min(devices, layers) + 1):
            _, plan = suffix(0, devices, stages)
            if plan:
                cost = objective(plan, batches, alpha, weight)
                if cost < best_cost:
                    best_cost, best_plan = cost, plan
        suffix.cache_clear()
    return best_cost, best_plan



def tune_parameters(evaluate):
    """Coarse starts followed by strict local improvements at decreasing steps."""
    seeds = [(0., 0.), (0., 1.), (1., 1.), (2., 1.), (2., 4.), (3., 4.)]
    best = min(seeds, key=lambda pair: evaluate(*pair))
    for alpha_step, weight_step in ((1., 2.), (.5, 1.), (.25, .5)):
        while True:
            alpha, weight = best
            neighbors = [(alpha + da, weight + dw) for da, dw in (
                (-alpha_step, 0), (alpha_step, 0), (0, -weight_step), (0, weight_step))
                         if 0 <= alpha + da <= 3 and 0 <= weight + dw <= 4]
            selected = min([best, *neighbors], key=lambda pair: evaluate(*pair))
            if selected == best:
                break
            best = selected
    return best
