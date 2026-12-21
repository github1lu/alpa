"""Rank strict cut reversals under independent and correlated timing stress."""
import argparse
from itertools import product
import json
from pathlib import Path

from alpa.pipeline_parallel.zb_joint import evaluate
from study_joint_cpu_both_cuts_fit import PHASES, compute_grid, fixture, load_tables
from study_joint_cpu_cap_holdout import model
from study_joint_cpu_cut_sensitivity import FIELDS, variants


def correlated(pair):
    yield None, pair
    for field in (*FIELDS, None):
        affected = FIELDS if field is None else (field,)
        for delta in (-1, 1):
            moved = []
            for cut in pair:
                durations = [list(row) for row in cut]
                for stage, phase in affected:
                    durations[stage][phase] += delta
                moved.append(tuple(map(tuple, durations)))
            if min(x for cut in moved for row in cut for x in row) >= 0:
                yield (field, delta), tuple(moved)


def run(log):
    tables = load_tables(log)
    prepared = fixture()[-1]
    witnesses = compute_grid(tables, prepared, collect=True)
    unique = {(w["delay"], w["profiles"]) for w in witnesses}
    assert len(witnesses) == 162 and len(unique) == 81
    memo = {}

    def scores(name, phases, delay):
        key = name, phases, delay
        if key not in memo:
            problem = model(name, prepared[name], 4, phases, delay)
            memo[key] = sorted((evaluate(problem, o).time, o) for o in tables[name])
        return memo[key]

    modes = (("coordinate", variants, tuple(product((-1, 0, 1), repeat=2))),
             ("correlated", correlated, ((-1, -1), (0, 0), (1, 1))))
    records = []
    for w in witnesses:
        phases = tuple(PHASES[i] for i in w["profiles"])
        cap = w["caps"]
        cache_key = w["delay"], w["profiles"], cap
        for family, factory, shifts in modes:
            count = preserved = 0
            min_uncapped = min_capped = None
            worst_uncapped = worst_capped = None
            for tweak, pair in factory(phases):
                for shift in shifts:
                    delay = tuple(x + y for x, y in zip(w["delay"], shift))
                    if min(delay) < 0:
                        continue
                    a_rows, b_rows = (scores(name, p, delay) for name, p in zip(("A", "B"), pair))
                    a_cap = next(t for t, order in a_rows if all(
                        m <= c for m, c in zip(tables["A"][order], cap)))
                    b_cap = next(t for t, order in b_rows if all(
                        m <= c for m, c in zip(tables["B"][order], cap)))
                    free = b_rows[0][0] - a_rows[0][0]
                    limited = a_cap - b_cap
                    if min_uncapped is None or free < min_uncapped:
                        min_uncapped, worst_uncapped = free, (tweak, shift)
                    if min_capped is None or limited < min_capped:
                        min_capped, worst_capped = limited, (tweak, shift)
                    count += 1
                    preserved += free > 0 and limited > 0
            result = dict(family=family, witness=cache_key, tested=count,
                          preserved=preserved, min_uncapped=min_uncapped, min_capped=min_capped,
                          worst_uncapped=worst_uncapped, worst_capped=worst_capped)
            records.append(result)
            print(json.dumps(result), flush=True)

    summary = []
    for family, _, _ in modes:
        subset = [r for r in records if r["family"] == family]
        robust = [r for r in subset if min(r["min_uncapped"], r["min_capped"]) > 0]
        best = max(subset, key=lambda r: (min(r["min_uncapped"], r["min_capped"]),
                                         r["preserved"] / r["tested"]))
        summary.append(dict(family=family, robust=len(robust),
                            distinct_robust=len({r["witness"][:2] for r in robust}), best=best))
    print(json.dumps(dict(summary=summary, evaluated_profile_lag_pairs=len(memo))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("switch_log", type=Path)
    run(parser.parse_args().switch_log)
