"""Reproduce archived phase stress and search the screened placement graph."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

from compare_zb_cost_models import dp
from evaluate import simulate_stages
from placement_pool import enumerate_pool
from profiled_hill_climb import neighbors


def perturb(snapshot, start, end, direction):
    """Full stress from driver revision 08168f1, preserving combined backward."""
    profiles = []
    for row in snapshot["profiles"]:
        first, last, _, _ = row["stage"]
        f, b, w = row["phases"]
        if first and None not in (f, b, w):
            overlap = max(0, min(last, end) - max(first, start))
            signed = direction * (2 * overlap - (last - first)) / (last - first)
            total = b + w
            w += abs(signed) * ((.95 if signed > 0 else .05) * total - w)
            b = total - w
            assert min(b, w) >= 0 and math.isclose(b + w, total)
        profiles.append(dict(row, phases=[f, b, w]))
    return dict(snapshot, profiles=profiles)


def search(seeds, adjacent, replay, budget=64):
    if budget < len(set(seeds)):
        raise ValueError("Budget must cover the seed placements")
    scores = {}
    expanded = []

    def add(plan):
        if plan not in scores and len(scores) < budget:
            scores[plan] = replay(plan)

    for seed in seeds:
        add(seed)
    pending = set(scores)
    while pending and len(scores) < budget:
        current = min(pending, key=lambda p: (scores[p], p))
        pending.remove(current)
        expanded.append(current)
        for nxt in adjacent[current]:
            if len(scores) == budget:
                break
            if nxt not in scores:
                add(nxt)
                pending.add(nxt)
    best = min(scores, key=lambda p: (scores[p], p))
    return best, scores, expanded


def reachable(seeds, adjacent):
    seen = set(seeds)
    frontier = list(seen)
    while frontier:
        for nxt in adjacent[frontier.pop()]:
            if nxt not in seen:
                seen.add(nxt)
                frontier.append(nxt)
    return seen


def run(snapshot_path, archive_path):
    raw = snapshot_path.read_bytes()
    snapshot = json.loads(raw)
    initial = enumerate_pool(snapshot)["plans"]
    keys = {key: row["stages"] for key, row in initial.items()}
    ids = {value: key for key, value in keys.items()}
    config_counts = list(map(len, snapshot["configs"]))
    adjacent = {
        key: sorted(ids[n] for n in neighbors(plan, config_counts, 1) if n in ids)
        for key, plan in keys.items()
    }
    assert len(keys) == 4004
    rows = []
    with archive_path.open() as stream:
        records = [r for r in csv.DictReader(stream)
                   if r["case"] in {"selected", "held_out"} and r["stress_pct"] == "100"]
    assert len(records) == 18

    def shape_class(key):
        return tuple(stage.mesh for stage in keys[key])

    cases = {}
    for record in records:
        assert hashlib.sha256(raw).hexdigest() == record["snapshot_sha256"]
        assert snapshot["cache_sha256"] == record["profile_cache_sha256"]
        start, end = (int(record[k]) for k in ("window_start", "window_end"))
        direction = 1 if record["direction"] == "increase_W_inside" else -1
        case_key = start, end, direction
        if case_key not in cases:
            stressed = perturb(snapshot, start, end, direction)
            plans = enumerate_pool(stressed)["plans"]
            assert {k: r["stages"] for k, r in plans.items()} == keys
            candidates = tuple(dp.Candidate(*r["stage"], r["devices"], r["limit"],
                                            *r["phases"])
                               for r in stressed["profiles"]
                               if r["limit"] >= 0 and None not in r["phases"])
            _, direct = dp.solve(candidates, 12, 4, 4, .5, .5)
            seeds = ("p3322", ids[tuple(c[:4] for c in direct)])
            cases[case_key] = plans, seeds, reachable(seeds, adjacent)
        plans, seeds, component = cases[case_key]
        delay = float(record["transfer_ms"])

        def replay(key, trace=False):
            metrics, events = simulate_stages(plans[key]["phase_seconds"], 4,
                                              delay / 1000, True, integrated=True)
            return events if trace else metrics["time"] * 1000

        started = perf_counter()
        full = {key: replay(key) for key in plans}
        exhaustive_seconds = perf_counter() - started
        optimal = min(full, key=lambda key: (full[key], key))
        assert seeds == (record["original_zb_placement"], record["dp_zb_placement"])
        assert optimal == record["exhaustive_zb_placement"]
        for key, field in zip((*seeds, optimal), ("original_zb", "dp_zb", "exhaustive_zb")):
            assert abs(full[key] - float(record[field + "_ms"])) <= .001

        started = perf_counter()
        best, scores, expanded = search(seeds, adjacent, replay)
        elapsed = perf_counter() - started
        assert (best, scores, expanded) == search(seeds, adjacent, full.__getitem__)
        assert scores.keys() <= plans.keys() and len(scores) <= 64
        origin = full[seeds[0]]
        gain = origin - scores[best]
        assert scores[best] <= min(map(full.__getitem__, seeds))
        reachable_best = min(component, key=lambda key: (full[key], key))
        headroom = origin - full[optimal]
        reachable_headroom = origin - full[reachable_best]
        optimum_ids = {k for k, value in full.items() if abs(value - full[optimal]) <= 1e-9}
        eligible_optima = {k for k in optimum_ids if shape_class(k) in
                           {shape_class(seed) for seed in seeds}}
        diagnosis = "found"
        first_optimum_replay = None
        if best not in optimum_ids:
            if not eligible_optima:
                diagnosis = "outside_seed_mesh_classes"
            elif not (eligible_optima & component):
                diagnosis = "disconnected"
            else:
                diagnosis = "reachable_beyond_budget"
                _, continuation, _ = search(seeds, adjacent, full.__getitem__, len(component))
                first_optimum_replay = next(i for i, key in enumerate(continuation, 1)
                                            if key in optimum_ids)

        def describe(key):
            return dict(id=key, ms=full[key], cuts=[0, *(s.end for s in keys[key])],
                        configs=[s.config for s in keys[key]], meshes=shape_class(key))

        row = dict(case=record["case"], window=[start, end], direction=direction, delay_ms=delay,
                   original=describe(seeds[0]), direct=describe(seeds[1]), selected=describe(best),
                   exhaustive=describe(optimal), reachable_best=describe(reachable_best),
                   gain_ms=gain, gain_pct=100 * gain / origin,
                   capture=None if abs(headroom) <= 1e-9 else gain / headroom,
                   reachable_capture=None if abs(reachable_headroom) <= 1e-9 else gain / reachable_headroom,
                   replay_count=len(scores), search_seconds=elapsed,
                   exhaustive_seconds=exhaustive_seconds, evaluated=list(scores.items()),
                   expanded=expanded, reachable_count=len(component), diagnosis=diagnosis,
                   first_optimum_replay=first_optimum_replay,
                   archive_snapshot_sha256=record["snapshot_sha256"])
        if record["case"] == "selected":
            row["task_traces_seconds"] = {key: replay(key, True) for key in
                                          sorted({*seeds, best, optimal})}
        print(json.dumps(row), flush=True)
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    run(args.snapshot, args.archive)


if __name__ == "__main__":
    main()
