"""Exact DP surrogates for feasible ZeroBubble stage placement."""
from dataclasses import dataclass
from functools import lru_cache
import math


@dataclass(frozen=True)
class CostModel:
    family: str
    primary: float
    secondary: float = 0.
    position: float = 0.
    combined_front: bool = False

    def critical(self, stage):
        return stage.f + stage.b + (
            stage.w if self.combined_front and stage.start == 0 else 0.)

    def stage_cost(self, stage, depth, index):
        if self.family == "critical":
            return self.primary * self.critical(stage)
        if self.family in ("bubble", "split_bubble", "position"):
            # Stage zero runs the combined backward task after its input
            # gradient arrives. It has no independently deferrable W task.
            if stage.start == 0 and self.family != "bubble":
                residual = stage.f + stage.b + stage.w
            else:
                residual = max(0., stage.f + stage.b - self.primary * stage.w)
            position_weight = 1. + self.position * (depth - 1 - index) / (depth - 1)
            return self.secondary * (depth - 1) / depth * position_weight * residual
        return 0.

    def edge_cost(self, left, right):
        if self.family != "adjacent" or left is None:
            return 0.
        forward = self.primary * abs(left.f - right.f)
        # Compare split backward times only when both stages split backward.
        backward = self.secondary * abs(left.b - right.b) if left.start else 0.
        return forward + backward

    def score(self, plan, batches):
        depth = len(plan)
        return (
            batches * max(s.f + s.b + s.w for s in plan)
            + sum(self.stage_cost(s, depth, i) for i, s in enumerate(plan))
            + sum(self.edge_cost(a, b) for a, b in zip(plan, plan[1:]))
            + (self.secondary * max(map(self.critical, plan)) if self.family == "critical" else 0.))


def solve(candidates, layers, devices, batches, model, *, boundary_penalty=None,
          stage_allowed=None, window_allowed=None):
    """Solve the surrogate with optional additive, nonnegative adjacent edge costs.

    The callback receives two consecutive stage candidates and returns seconds
    for that pair's contribution to the complete placement objective.
    The optional stage predicate receives (candidate, total depth, position).
    A window predicate receives (predecessor, candidate, successor, depth,
    position), with None at the two pipeline endpoints.
    """
    if model.family not in ("bubble", "split_bubble", "critical", "position", "adjacent"):
        raise ValueError(f"Unknown objective {model.family}")
    if not all(math.isfinite(x) and x >= 0
               for x in (model.primary, model.secondary, model.position)):
        raise ValueError("Expected finite nonnegative coefficients")

    by_start = [[] for _ in range(layers)]
    workloads, criticals = set(), set()
    for stage in candidates:
        load = stage.f + stage.b + stage.w
        critical = model.critical(stage)
        by_start[stage.start].append((stage, load, critical))
        workloads.add(load)
        criticals.add(critical)
    uses_critical_peak = model.family == "critical" and model.secondary > 0
    critical_limits = sorted(criticals) if uses_critical_peak else (math.inf,)
    uses_edges = (boundary_penalty is not None or
                  (model.family == "adjacent" and (model.primary > 0 or model.secondary > 0)))

    @lru_cache(None)
    def boundary(left, right):
        if boundary_penalty is None or left is None:
            return 0.
        value = boundary_penalty(left, right)
        if not math.isfinite(value) or value < 0:
            raise ValueError("Expected finite nonnegative boundary cost")
        return value

    best, selected = math.inf, None

    @lru_cache(None)
    def allowed(stage, depth, index):
        return stage_allowed is None or stage_allowed(stage, depth, index)

    keeps_previous = uses_edges or window_allowed is not None

    @lru_cache(None)
    def window(left, stage, right, depth, index):
        return window_allowed is None or window_allowed(left, stage, right, depth, index)

    for cap in sorted(workloads):
        if batches * cap >= best:
            break
        for critical_cap in critical_limits:
            if uses_critical_peak and batches * cap + model.secondary * critical_cap >= best:
                break
            for depth in range(2, min(layers, devices) + 1):
                @lru_cache(None)
                def suffix(start, left, stages, previous, older):
                    if stages == 0:
                        if (start == layers and left == 0
                                and window(older, previous, None, depth, depth - 1)):
                            return 0., ()
                        return math.inf, ()
                    if left < stages or layers - start < stages:
                        return math.inf, ()
                    low, plan = math.inf, ()
                    for stage, load, critical in by_start[start]:
                        if (load > cap or critical > critical_cap or stage.devices > left
                                or stage.limit < stages - 1
                                or not allowed(stage, depth, depth - stages)):
                            continue
                        if (previous is not None
                                and not window(older, previous, stage, depth, depth - stages - 1)):
                            continue
                        rest, tail = suffix(stage.end, left - stage.devices, stages - 1,
                                            stage if keeps_previous else None,
                                            previous if window_allowed is not None else None)
                        cost = (rest + model.stage_cost(stage, depth, depth - stages)
                                + model.edge_cost(previous, stage)
                                + boundary(previous, stage))
                        if cost < low:
                            low, plan = cost, (stage, *tail)
                    return low, plan

                _, plan = suffix(0, devices, depth, None, None)
                suffix.cache_clear()
                if plan:
                    value = model.score(plan, batches) + sum(
                        boundary(left, right) for left, right in zip(plan, plan[1:]))
                    if value < best:
                        best, selected = value, plan
    return best, selected
