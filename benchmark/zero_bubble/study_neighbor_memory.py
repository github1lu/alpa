"""Check incident-transfer memory windows against complete DAG and placement pools."""
from dataclasses import replace
from functools import lru_cache
from itertools import product
import json
from random import Random
from statistics import mean
from time import process_time

from causal_memory import peak_bound
from compare_zb_cost_models import models
from neighbor_memory import NeighborMemory
from placement_pool import enumerate_plans
from study_memory_admission import REFERENCE, make_candidates

SEED = 77148


def bytes_on_link(left, right):
    if left is None or right is None:
        return 0, 0
    mismatch = 26 if left.config != right.config else 0
    shape = 17 * abs(left.devices - right.devices)
    base = 24 + 5*(left.end-left.start+right.end-right.start)
    size = base + mismatch + shape
    return size, size//2 + 11


def study():
    rng = Random(SEED)
    rows = []
    full_dag_checks = 0
    candidate_plans = 0
    for case, (groups, devices, batches) in enumerate(product((5, 6, 7, 8), (3, 4), (3, 6, 10))):
        stages, profiles = make_candidates(rng, groups, devices)
        plans = [plan for plan in enumerate_plans(stages, groups, devices) if len(plan) >= 2]
        candidate_plans += len(plans)
        graphs = {depth: NeighborMemory(depth, batches) for depth in range(2, devices+1)}

        @lru_cache(None)
        def local_peak(stage, depth, i):
            return graphs[depth].role_peak(i, profiles[stage])

        @lru_cache(None)
        def complete_peak(left, stage, right, depth, i):
            return graphs[depth].role_peak(i, profiles[stage], bytes_on_link(left, stage),
                                           bytes_on_link(stage, right))

        def windows(plan):
            return [(plan[i-1] if i else None, stage,
                     plan[i+1] if i+1 < len(plan) else None, len(plan), i)
                    for i, stage in enumerate(plan)]

        def full_envelope(plan):
            return max(complete_peak(*window) for window in windows(plan))

        # Verify a subset with the unprojected max-flow oracle over all
        # physical local and staging storage. This does not use query windows
        # to accumulate peaks; it composes their declared storage sizes first.
        for plan in rng.sample(plans, 5):
            graph = graphs[len(plan)]
            sizes = {}
            for left, stage, right, _, i in windows(plan):
                sizes.update(graph.role_sizes(i, profiles[stage], bytes_on_link(left, stage),
                                              bytes_on_link(stage, right)))
            assert len(sizes) == len(graph.storage)
            full = peak_bound(graph.parents, [replace(buffer, size=sizes[i])
                                              for i, buffer in enumerate(graph.storage)])
            expected = [profiles[stage].persistent +
                        max(profiles[stage].update, full[str(i)][0])
                        for i, stage in enumerate(plan)]
            assert expected == [complete_peak(*window) for window in windows(plan)]
            full_dag_checks += 1

        peaks = {plan: full_envelope(plan) for plan in plans}
        for budget in (430, 620, 850, 1100):
            start = process_time()
            _, legacy = models.solve(
                stages, groups, devices, batches, REFERENCE,
                stage_allowed=lambda stage, depth, i: local_peak(stage, depth, i) <= budget)
            local_cpu = process_time() - start
            start = process_time()
            score, new = models.solve(
                stages, groups, devices, batches, REFERENCE,
                window_allowed=lambda left, stage, right, depth, index:
                complete_peak(left, stage, right, depth, index) <= budget)
            full_cpu = process_time() - start
            feasible = [plan for plan in plans if peaks[plan] <= budget]
            expected = min((REFERENCE.score(plan, batches) for plan in feasible), default=None)
            if expected is None:
                assert new is None
            else:
                assert new in feasible and abs(score-expected) <= 1e-12
            rows.append(dict(case=case, groups=groups, devices=devices, batches=batches, budget=budget,
                             eligible=len(feasible), complete_peak=peaks[new] if new else None,
                             local_winner_full_peak=peaks[legacy] if legacy else None,
                             local_plan=[s[:4] for s in legacy] if legacy else None,
                             window_plan=[s[:4] for s in new] if new else None,
                             local_cpu=local_cpu, window_cpu=full_cpu))
    over = [r for r in rows if r["local_winner_full_peak"] is not None
            and r["local_winner_full_peak"] > r["budget"]]
    return dict(seed=SEED, full_dag_equivalence_checks=full_dag_checks,
                candidate_plans=candidate_plans, score_checks=len(rows),
                locally_admitted_but_over_budget=len(over),
                corrected_admissions=sum(r["complete_peak"] is not None for r in over),
                no_complete_feasible=sum(r["complete_peak"] is None for r in rows),
                mean_cpu={k: mean(r[k] for r in rows) for k in ("local_cpu", "window_cpu")},
                timing_note="Window predicates were pre-warmed during exhaustive matching.",
                rows=rows)


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
