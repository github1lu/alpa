"""Bounded direct-DP comparison for mean versus topology-weighted edge costs."""
import json
from functools import lru_cache
from statistics import mean
from time import process_time

from compare_zb_cost_models import models
from resource_replay import replay_links
from study_boundary_penalty import REFERENCE, make_case

POLICIES = ("dedicated", "half_duplex", "fabric", "two_buses")
TRAIN_SEED = 583892
HELD_SEED = 841973


def work_items(seed, count, heldout):
    for p, policy in enumerate(POLICIES):
        for i in range(count):
            depth = (4, 6, 8, 10, 12)[i % 5] if heldout else (4, 6, 8)[i % 3]
            batches = (8, 16, 32)[i % 3]
            regime = (("aligned", "noisy", "aligned", "uniform", "reversed")[i % 5] if heldout
                      else ("aligned", "noisy", "aligned")[i % 3])
            name = f"{'held' if heldout else 'train'}-{policy}-{i}"
            case_seed = seed + 113*p + i
            yield make_case(name, case_seed, regime, depth, batches), policy, case_seed


def resources_for(policy, depth):
    if policy == "fabric":
        return [("fabric", "fabric") for _ in range(depth - 1)]
    if policy == "two_buses":
        return [("forward", "backward") for _ in range(depth - 1)]
    if policy == "half_duplex":
        return [(str(i), str(i)) for i in range(depth - 1)]
    return [(f"{i}:F", f"{i}:B") for i in range(depth - 1)]


def ticks(values):
    return [tuple(round(value*1e6) for value in row) for row in values]


def solve(case, policy, weight, power):
    if policy not in ("fabric", "two_buses"):
        power = 0.

    @lru_cache(None)
    def edge(cut, left, right):
        return weight*case.batches*sum(case.estimated[cut, left, right])/(case.depth-1)**(1-power)

    def penalty(left, right):
        return edge(left.end, left.config, right.config)

    start = process_time()
    _, plan = models.solve(case.candidates, case.groups, case.depth*2, case.batches, REFERENCE,
                           boundary_penalty=penalty if weight else None)
    cpu = process_time() - start
    delays = [case.reference[a.end, a.config, b.config] for a, b in zip(plan, plan[1:])]
    latency, _ = replay_links(ticks([s[-3:] for s in plan]), case.batches, ticks(delays),
                              resources_for(policy, case.depth))
    return latency/1e6, [s[:4] for s in plan], cpu


def study():
    training = list(work_items(TRAIN_SEED, 12, False))
    heldout = list(work_items(HELD_SEED, 30, True))
    by_name = {case.name: (case, policy) for case, policy, _ in training + heldout}

    @lru_cache(None)
    def cached(name, weight, power):
        case, policy = by_name[name]
        return solve(case, policy, weight, power)

    def predict(name, params):
        case, policy = by_name[name]
        return cached(name, params[0], params[1] if policy in ("fabric", "two_buses") else 0.)

    def tune(allow_topology):
        visited = {}

        def score(params):
            if params not in visited:
                total = mean(predict(c.name, params)[0] / predict(c.name, (0., 0.))[0]
                             for c, _, _ in training)
                visited[params] = total
            return visited[params]

        chosen = min(((w, float(allow_topology)) for w in (0., .125, .25, .5, 1., 2.)),
                     key=score)
        for step in (.25, .125, .0625):
            a, b = chosen
            if allow_topology:
                options = [(a-step, b), (a+step, b)] if step != .125 else [(a, .5), (a, 0.)]
            else:
                options = [(a-step, b), (a+step, b)]
            chosen = min([chosen, *(p for p in options if 0 <= p[0] <= 2.)], key=score)
        return chosen, [dict(weight=w, power=q, training_ratio=v) for (w, q), v in visited.items()]

    baseline, base_proposals = tune(False)
    contender, alt_proposals = tune(True)
    rows = []
    for case, policy, seed in heldout:
        fixed, fixed_plan, old_cpu = predict(case.name, baseline)
        new, new_plan, new_cpu = predict(case.name, contender)
        rows.append(dict(case=case.name, seed=seed, policy=policy, regime=case.scenario,
                         depth=case.depth, batches=case.batches, baseline_seconds=fixed,
                         treatment_seconds=new, baseline_plan=fixed_plan, treatment_plan=new_plan,
                         gain_pct=100*(1-new/fixed), baseline_cpu=old_cpu, treatment_cpu=new_cpu))
    return dict(training_seed=TRAIN_SEED, heldout_seed=HELD_SEED,
                baseline_parameters=baseline, treatment_parameters=contender,
                baseline_proposals=base_proposals, treatment_proposals=alt_proposals,
                heldout_rows=rows,
                heldout_mean_gain_pct=mean(row["gain_pct"] for row in rows),
                by_policy={name: mean(row["gain_pct"] for row in rows if row["policy"] == name)
                           for name in POLICIES})


if __name__ == "__main__":
    started = process_time()
    output = study()
    output["cpu_seconds"] = process_time()-started
    print(json.dumps(output, indent=2))
