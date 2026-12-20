"""Screen a serial fabric bottleneck surrogate on small exhaustive pools."""
from functools import lru_cache
import json
from statistics import mean
from time import process_time

from compare_zb_cost_models import models
from placement_pool import enumerate_plans
from resource_replay import replay_links
from study_boundary_penalty import REFERENCE, make_case
from study_topology_weight import ticks

TRAIN_SEED = 982341
HELD_SEED = 119897


def items(heldout):
    regimes = ("aligned", "noisy", "uniform", "reversed") if heldout else ("aligned", "noisy", "aligned")
    for i in range(80 if heldout else 36):
        seed = (HELD_SEED if heldout else TRAIN_SEED) + i
        depth = 2 + i % 3
        case = make_case(f"{'held' if heldout else 'train'}-{i}", seed,
                         regimes[i % len(regimes)], depth, (4, 8, 16, 32)[i % 4])
        yield case, seed


def terms(case, plan):
    load = max(sum(stage[-3:]) for stage in plan)
    communication = sum(sum(case.estimated[a.end, a.config, b.config])
                        for a, b in zip(plan, plan[1:]))
    bubbles = sum(REFERENCE.stage_cost(stage, case.depth, i) for i, stage in enumerate(plan))
    return load, communication, bubbles


def objective(case, values, mode, weight):
    load, comm, bubble = values
    if mode == "mean":
        return case.batches*(load + weight*comm/(case.depth-1)) + bubble
    return case.batches*max(load, weight*comm) + bubble


def study():
    train, held = list(items(False)), list(items(True))
    per_name = {c.name: c for c, _ in train + held}

    @lru_cache(None)
    def pool(name):
        case = per_name[name]
        return [(plan, terms(case, plan))
                for plan in enumerate_plans(case.candidates, case.groups, case.depth*2)]

    @lru_cache(None)
    def replay(name, plan):
        case = per_name[name]
        costs = ticks([stage[-3:] for stage in plan])
        edges = ticks([case.reference[a.end, a.config, b.config] for a, b in zip(plan, plan[1:])])
        elapsed, _ = replay_links(costs, case.batches, edges, [("fabric", "fabric")] * len(edges))
        return elapsed

    @lru_cache(None)
    def selected(name, mode, coefficient):
        case = per_name[name]
        plan, values = min(pool(name), key=lambda entry: objective(case, entry[1], mode, coefficient))
        return plan, replay(name, plan), objective(case, values, mode, coefficient)

    def tune(mode):
        tried = {}

        def score(value):
            if value not in tried:
                tried[value] = mean(
                    selected(c.name, mode, value)[1]/selected(c.name, "mean", 0)[1] for c, _ in train)
            return tried[value]

        chosen = min((0., .125, .25, .5, 1., 2.), key=score)
        for step in (.25, .125, .0625):
            neighbors = [chosen, *(k for k in (chosen-step, chosen+step) if 0 <= k <= 2)]
            chosen = min(neighbors, key=score)
        return chosen, tried

    baseline, baseline_trials = tune("mean")
    alternative, alt_trials = tune("bottleneck")
    # Reproduce the existing mean-cost DP for a representative case set.
    for case, _ in train[::6] + held[::13]:
        def penalty(left, right):
            return baseline*case.batches*sum(
                case.estimated[left.end, left.config, right.config])/(case.depth-1)

        dp_value, _ = models.solve(case.candidates, case.groups, 2*case.depth,
                                   case.batches, REFERENCE, boundary_penalty=penalty)
        assert abs(dp_value - selected(case.name, "mean", baseline)[2]) < 1e-12

    rows = []
    for case, seed in held:
        old, base_time, _ = selected(case.name, "mean", baseline)
        new, new_time, _ = selected(case.name, "bottleneck", alternative)
        rows.append(dict(name=case.name, seed=seed, depth=case.depth, batches=case.batches,
                         regime=case.scenario, plans=len(pool(case.name)), old_ticks=base_time,
                         new_ticks=new_time, gain_pct=100*(1-new_time/base_time),
                         old_plan=[s[:4] for s in old], new_plan=[s[:4] for s in new]))
    return dict(train_seed=TRAIN_SEED, heldout_seed=HELD_SEED, baseline_weight=baseline,
                treatment_weight=alternative, baseline_trials=baseline_trials,
                treatment_trials=alt_trials, heldout=rows,
                heldout_mean_gain_pct=mean(row["gain_pct"] for row in rows),
                by_regime={name: mean(row["gain_pct"] for row in rows if row["regime"] == name)
                           for name in ("aligned", "noisy", "uniform", "reversed")})


if __name__ == "__main__":
    start = process_time()
    output = study()
    output["cpu_seconds"] = process_time()-start
    print(json.dumps(output, indent=2))
