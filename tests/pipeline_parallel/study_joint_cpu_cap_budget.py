"""Equal-score search and admission ablations on a frozen CPU order pool."""
import argparse
from collections import Counter
from dataclasses import replace
from itertools import product
import json
from pathlib import Path

from alpa.pipeline_parallel.zb_joint import build_problem, evaluate, search
from alpa.pipeline_parallel.zero_bubble import schedule_tasks
from study_joint_cpu_cap_timing import CAPS, DELAYS, PROFILES, emitter_fixture, load_orders


BUDGETS = (4, 8, 16, 32, 64)


def run(path, *, quota=False):
    order_pool = load_orders(path)
    prepared = emitter_fixture()[-1]
    names = ("A", "B")
    neighbors = {"A": ("B",), "B": ("A",)}
    totals = {}
    for a, b, delays in product(range(4), range(4), DELAYS):
        base = {}
        for name, profile in (("A", PROFILES[a]), ("B", PROFILES[b])):
            pipeline = prepared[name]
            updates = tuple((i, m, 1) for i, m in pipeline.apply_grad_placement.items())
            base[name] = build_problem(name, profile, 4, (delays,), schedule_tasks,
                                       dependency=pipeline.dependency, updates=updates)
        ranked = sorted((evaluate(base[name], order).time, name, order)
                        for name, pool in order_pool.items() for order in pool)
        for caps in CAPS:
            problems = {}
            witnesses = {}
            for name, problem in base.items():
                peaks_for_order = order_pool[name]

                def fits(peak):
                    return all(peak[m] <= caps[m] for m in peak)

                def admission(execution, peak_table=peaks_for_order):
                    order = tuple(tuple(t for t in execution.trace
                                        if t[0] == m and t[1] != "U") for m in range(2))
                    peak = peak_table[order]
                    return ("modeled_fit" if fits(peak) else "over_cap"), peak

                if not fits(peaks_for_order[problem.existing_order]):
                    witnesses[name] = min(
                        (order for order, peak in peaks_for_order.items() if fits(peak)),
                        key=lambda order: (sum(peaks_for_order[order].values()), order),
                        default=problem.existing_order)
                problems[name] = replace(problem, memory=admission)
            oracle = next((v for v in ranked if fits(order_pool[v[1]][v[2]])), None)
            for budget in BUDGETS:
                shared = dict(budget=budget)
                arms = {
                    "joint": (search(problems, neighbors, names, **shared),),
                    "cut_only": (search(problems, neighbors, names, change_order=False, **shared),),
                    "order_A": (search(problems, neighbors, ("A",), change_placement=False, **shared),),
                    "balanced": tuple(search(problems, neighbors, (n,), budget=budget // 2,
                                             change_placement=False) for n in names),
                    "no_over_cap": (search(problems, neighbors, names, expand_over_cap=False,
                                           **shared),),
                    "assisted": (search(problems, neighbors, names, initial_orders=witnesses,
                                        **shared),),
                }
                if quota:
                    arms["quota"] = (search(problems, neighbors, names,
                                             placement_quota=budget // (2 * len(names)),
                                             **shared),)
                row = {}
                for arm, results in arms.items():
                    scored = [v for r in results for v in r.scores]
                    assert len(scored) <= budget
                    assert len({(s.placement, s.order) for s in scored}) == len(scored)
                    winners = [r.winner for r in results if r.winner is not None]
                    winner = min(winners, key=lambda v: (v.execution.time, v.placement, v.order),
                                 default=None)
                    if winner:
                        assert oracle is not None and fits(winner.peaks)
                        gap = winner.execution.time - oracle[0]
                        assert gap >= 0
                    else:
                        gap = None
                    status = ("both_infeasible" if oracle is None else "missed_feasible"
                              if winner is None else "optimal" if gap == 0 else "suboptimal")
                    if arm in ("joint", "quota") and budget == 64:
                        assert len(scored) == 54 and status in ("optimal", "both_infeasible")
                    totals.setdefault((budget, arm), Counter())[status] += 1
                    row[arm] = dict(status=status, gap=gap, winner=winner.placement if winner else None,
                                    scores=len(scored), over_cap=sum(r.over_cap_turns for r in results))
                    if quota:
                        row[arm].update(invalid=sum(r.invalid for r in results),
                                        rejected=sum(s.memory_status == "over_cap" for s in scored),
                                        placements=Counter(s.placement for s in scored))
                print(json.dumps(dict(profiles=[a, b], delays=delays, caps=caps,
                                      budget=budget, oracle=oracle[:2] if oracle else None,
                                      arms=row)), flush=True)
    print(json.dumps(dict(summary=[dict(budget=k[0], arm=k[1], **v)
                                   for k, v in sorted(totals.items())])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("order_log", type=Path)
    parser.add_argument("--quota", action="store_true")
    args = parser.parse_args()
    run(args.order_log, quota=args.quota)
