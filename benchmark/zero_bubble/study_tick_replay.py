"""Test exact-unit invariance for workloads defined on an integer time lattice."""
import argparse
from collections import defaultdict
from itertools import chain
import json
from pathlib import Path

from resource_replay import replay_links
from study_resource_replay import cases

UNIT = .0001
HELD_SEEDS = tuple(range(51877, 51885))


def ticks(rows, factor=1):
    result = []
    for row in rows:
        values = tuple(round(x / UNIT) for x in row)
        assert all(abs(x - v*UNIT) < 1e-12 for x, v in zip(row, values))
        result.append(tuple(v*factor for v in values))
    return result


def check(case, costs, batches, delays, seed):
    row = dict(case=case, seed=seed)
    for name, resources in (
            ("unreserved", None),
            ("per_edge", [(str(i), str(i)) for i in range(len(delays))]),
            ("fabric", [("fabric", "fabric")] * len(delays))):
        fp, float_trace = replay_links(costs, batches, delays, resources)
        exact, trace = replay_links(ticks(costs), batches, ticks(delays), resources)
        scaled, scaled_trace = replay_links(ticks(costs, 7), batches, ticks(delays, 7), resources)
        assert scaled == exact*7
        assert list(scaled_trace) == list(trace)
        assert all(scaled_trace[key] == (7*a, 7*b) for key, (a, b) in trace.items())
        assert isinstance(exact, int)
        delta = exact*UNIT - fp
        if resources is None:
            assert abs(delta) < 1e-9, (case, seed, fp, exact)
        row[name] = dict(float_seconds=fp, tick_count=exact, delta_seconds=delta,
                         order_changed=list(float_trace) != list(trace))
    return row


def summarize(rows):
    return {name: dict(
        compared=len(rows), changed=sum(abs(r[name]["delta_seconds"])>1e-9 for r in rows),
        order_changed=sum(r[name]["order_changed"] for r in rows),
        biggest_abs_ms=1000*max(abs(r[name]["delta_seconds"]) for r in rows),
        old_over_5pct=sum(r[name]["float_seconds"] >= r["unreserved"]["float_seconds"]*1.05
                          for r in rows),
        exact_over_5pct=sum(r[name]["tick_count"]*100 >= r["unreserved"]["tick_count"]*105
                            for r in rows))
            for name in ("unreserved", "per_edge", "fabric")}


def study(original):
    restored = [check(r["case"], r["costs"], r["microbatches"], r["edge_delays"], original["seed"])
                for r in original["cases"]]
    held = list(chain.from_iterable(
        (check(case, costs, mb, delays, seed) for case, costs, mb, delays in cases(seed))
        for seed in HELD_SEEDS))
    return dict(unit_seconds=UNIT, original=summarize(restored), heldout=summarize(held),
                original_rows=restored, heldout_rows=held)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    print(json.dumps(study(json.loads(args.baseline.read_text())), indent=2))
