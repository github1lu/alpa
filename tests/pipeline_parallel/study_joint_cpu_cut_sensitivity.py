"""Local paired timing sensitivity around a verified logical-cap witness."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

from alpa.pipeline_parallel.zb_joint import evaluate
from study_joint_cpu_both_cuts_fit import PHASES, fixture, load_tables
from study_joint_cpu_cap_holdout import model


FIELDS = ((0, 0), (0, 2), (1, 0), (1, 1), (1, 2))


def variants(profiles):
    yield None, profiles
    for cut, sheet in enumerate(profiles):
        for stage, phase in FIELDS:
            for delta in (-2, -1, 1, 2):
                if sheet[stage][phase] + delta < 0:
                    continue
                altered = [list(costs) for costs in sheet]
                altered[stage][phase] += delta
                changed = list(profiles)
                changed[cut] = tuple(map(tuple, altered))
                yield (cut, stage, phase, delta), tuple(changed)


def summary(witness, tables):
    prepared = fixture()[-1]
    original_delay = tuple(witness["delay"])
    original_caps = tuple(witness["caps"])
    pool = {n: tuple(table) for n, table in tables.items()}
    caps = [(original_caps[0], v) for v in (2648, 2840)]
    profiles = tuple(PHASES[i] for i in witness["profiles"])
    totals = Counter()
    memo = {}

    def times(name, phase, delay):
        key = name, phase, delay
        if key not in memo:
            task_graph = model(name, prepared[name], 4, phase, delay)
            memo[key] = sorted((evaluate(task_graph, o).time, o) for o in pool[name])
        return memo[key]

    for tweak, pair in variants(profiles):
        for shift in product((-1, 0, 1), repeat=2):
            delay = tuple(x + y for x, y in zip(original_delay, shift))
            if min(delay) < 0:
                continue
            group = ("both" if tweak is not None and any(shift) else "phase_only" if tweak is not None
                     else "lag_only" if any(shift) else "control")
            ranked = {n: times(n, p, delay) for n, p in zip(("A", "B"), pair)}
            free = {n: ranked[n][0][0] for n in ranked}
            for cap in caps:
                limited = {n: next(time for time, order in ranks if all(
                    peak <= bound for peak, bound in zip(tables[n][order], cap)))
                           for n, ranks in ranked.items()}
                uncapped_margin = free["B"] - free["A"]
                capped_margin = limited["A"] - limited["B"]
                status = ("strict" if uncapped_margin > 0 and capped_margin > 0 else
                          "uncapped_tie" if uncapped_margin == 0 else
                          "uncapped_prefers_B" if uncapped_margin < 0 else
                          "capped_tie" if capped_margin == 0 else "capped_prefers_A")
                if group == "control" and cap == original_caps:
                    assert (uncapped_margin, capped_margin) == (2, 1)
                totals[group, status] += 1
                print(json.dumps(dict(group=group, tweak=tweak, shift=shift, delay=delay, cap=cap,
                                      free=free, limited=limited, uncapped_margin=uncapped_margin,
                                      capped_margin=capped_margin, status=status)))
    print(json.dumps(dict(summary=[dict(group=g, status=s, count=v)
                                   for (g, s), v in sorted(totals.items())])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("switch_log", type=Path)
    parser.add_argument("both_cuts_log", type=Path)
    args = parser.parse_args()
    witness = next(row["witness"] for line in args.both_cuts_log.read_text().splitlines()
                   if line.startswith("{") and "witness" in (row := json.loads(line)))
    summary(witness, load_tables(args.switch_log))
