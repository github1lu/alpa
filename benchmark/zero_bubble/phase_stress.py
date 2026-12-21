"""Run the twelve-group GPT-350M phase stress experiment on CPU.

Requires matplotlib for the plot. Run with the archived snapshot and output
directory as positional arguments.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from time import monotonic

from compare_zb_cost_models import dp, placement_key
from evaluate import simulate_stages
from placement_pool import enumerate_pool
from profiled_hill_climb import Stage

LAYERS, DEVICES, BATCHES = 12, 4, 4
ALPHA, PENALTY_WEIGHT = 0.5, 0.5
LEVELS = (0, 25, 50, 75, 100)
HELD_OUT = ((2, 4), (5, 7), (8, 10), (10, 12))
HEADROOM_THRESHOLD, CAPTURE_THRESHOLD = 0.05, 0.5
DELAY_MS = 0.5


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)


def perturb(snapshot, window, direction, level):
    if level == 0:
        return snapshot
    first, last = window
    records = []
    for record in snapshot["profiles"]:
        start, end, _, _ = record["stage"]
        f, b, w = record["phases"]
        if start == 0 or None in (f, b, w):
            records.append(record)
            continue
        signed_mean = direction * sum(
            1 if first <= group < last else -1 for group in range(start, end)
        ) / (end - start)
        total = b + w
        target = (0.95 if signed_mean > 0 else 0.05) * total
        new_w = w + (level / 100) * abs(signed_mean) * (target - w)
        new_b = total - new_w
        if min(new_b, new_w) < 0 or not close(new_b + new_w, total):
            raise AssertionError((record["stage"], total, new_b, new_w))
        records.append(dict(record, phases=[f, new_b, new_w]))
    return dict(snapshot, profiles=records)


def describe(plans, placement, seconds, prefix):
    return {
        f"{prefix}_placement": placement,
        f"{prefix}_boundaries": [0, *(stage.end for stage in plans[placement]["stages"])],
        f"{prefix}_ms": seconds * 1000,
    }


def run(snapshot, snapshot_hash):
    placement = snapshot["placement"]
    if (placement["auto_layers"], placement["microbatches"],
            placement["microbatch_size"]) != (LAYERS, BATCHES, 1):
        raise ValueError("Expected twelve groups and four microbatches of size one")

    pool = enumerate_pool(snapshot)
    plans = pool["plans"]
    original = next(key for key, row in plans.items()
                    if row["stage_option"] == placement["stage_option"])
    if len(plans) != 4004 or original != "p3322":
        raise ValueError("Expected the archived 4,004-placement A40 pool with original p3322")
    ids = {row["stages"]: key for key, row in plans.items()}

    def replay_costs(costs, transfer_ms, split):
        metrics, _ = simulate_stages(costs, BATCHES, transfer_ms / 1000,
                                     split, integrated=split)
        return metrics["time"]

    def trial(case, window, direction, level, transfer_ms=0., search=True):
        stressed = perturb(snapshot, window, direction, level)
        screened = enumerate_pool(stressed)
        stressed_plans = screened["plans"]
        if (screened["counts"] != pool["counts"] or
                {key: plan["stages"] for key, plan in stressed_plans.items()} !=
                {key: plan["stages"] for key, plan in plans.items()}):
            raise AssertionError("Stress changed placement feasibility or IDs")

        row = dict(case=case, window_start=window[0], window_end=window[1],
                   direction="increase_W_inside" if direction == 1 else "decrease_W_inside",
                   stress_pct=level, transfer_ms=transfer_ms,
                   alpha=ALPHA, penalty_weight=PENALTY_WEIGHT,
                   low_w_share=0.05, high_w_share=0.95, sequence_length=1024,
                   microbatches=BATCHES, microbatch_size=1, feasible_placements=len(plans),
                   snapshot_sha256=snapshot_hash, profile_cache_sha256=snapshot["cache_sha256"])

        started = monotonic()
        replay = {key: replay_costs(plan["phase_seconds"], transfer_ms, True)
                  for key, plan in stressed_plans.items()}
        row["exhaustive_replay_seconds"] = monotonic() - started
        best = min(replay, key=replay.get)
        original_zb = replay[original]
        gap = original_zb - replay[best]
        headroom = gap / original_zb
        row.update(describe(plans, original, original_zb, "original_zb"))
        row.update(describe(plans, best, replay[best], "exhaustive_zb"))
        row.update(gap_ms=gap * 1000, headroom_pct=headroom * 100,
                   useful_headroom=headroom >= HEADROOM_THRESHOLD,
                   original_zb_rank=1 + sum(value < original_zb and not close(value, original_zb)
                                            for value in replay.values()))
        if not search:
            return row

        started = monotonic()
        baseline = replay_costs(stressed_plans[original]["phase_seconds"], transfer_ms, False)
        row["original_1f1b_replay_seconds"] = monotonic() - started
        archived_baseline = replay_costs(plans[original]["phase_seconds"], transfer_ms, False)
        if not close(baseline, archived_baseline):
            raise AssertionError("Stress changed original Alpa 1F1B latency")

        candidates = {
            Stage(*record["stage"]): dp.Candidate(*record["stage"], record["devices"],
                                                  record["limit"], *record["phases"])
            for record in stressed["profiles"]
            if None not in record["phases"] and record["limit"] >= 0
        }
        started = monotonic()
        score, winner = dp.solve(tuple(candidates.values()), LAYERS, DEVICES, BATCHES,
                                 ALPHA, PENALTY_WEIGHT)
        row["dp_search_seconds"] = monotonic() - started
        winner_id = ids[placement_key(winner)]

        started = monotonic()
        optimum = min(dp.objective(tuple(candidates[stage] for stage in plan["stages"]),
                                   BATCHES, ALPHA, PENALTY_WEIGHT) for plan in plans.values())
        row["objective_audit_seconds"] = monotonic() - started
        if not (close(score, optimum) and close(
                score, dp.objective(winner, BATCHES, ALPHA, PENALTY_WEIGHT))):
            raise AssertionError((case, window, direction, level, score, optimum))

        row.update(describe(plans, original, baseline, "original_1f1b"))
        row.update(describe(plans, winner_id, replay[winner_id], "dp_zb"))
        capture = None if close(gap, 0.) else (original_zb - replay[winner_id]) / gap
        changed = row["dp_zb_boundaries"] != row["original_zb_boundaries"]
        row.update(dp_objective_ms=score * 1000, exhaustive_objective_ms=optimum * 1000,
                   capture_pct=None if capture is None else capture * 100,
                   changed_boundaries=changed,
                   meaningful_response=(headroom >= HEADROOM_THRESHOLD and changed and
                                        capture is not None and capture >= CAPTURE_THRESHOLD))
        if level == 0 and (winner_id != "p3332" or
                           tuple(round(row[f"{curve}_ms"], 3) for curve in
                                 ("original_zb", "dp_zb", "exhaustive_zb")) !=
                           (122.602, 122.485, 122.320)):
            raise AssertionError(("Archived baseline mismatch", row))
        return row

    screen = [trial("screen", (start, start + 3), direction, 100, search=False)
              for start in range(1, LAYERS - 2) for direction in (1, -1)]
    max_gap = max(row["gap_ms"] for row in screen)
    # The screen is already ordered by the two tie-breakers.
    selected = next(row for row in screen if close(row["gap_ms"] / 1000, max_gap / 1000))
    selected_window = (selected["window_start"], selected["window_end"])
    selected_direction = 1 if selected["direction"] == "increase_W_inside" else -1
    selected["selected"] = True
    cases = [("selected", selected_window, selected_direction)]
    cases.extend(("held_out", window, direction) for window in HELD_OUT
                 for direction in (1, -1))
    sweeps = [trial(case, window, direction, level)
              for case, window, direction in cases for level in LEVELS]
    delay = [trial(case, window, direction, 100, DELAY_MS)
             for case, window, direction in cases]
    return screen, sweeps, delay


def write_plot(sweeps, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = [row for row in sweeps if row["case"] == "selected"]
    fig, (latency, capture) = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    for field, label, style in (
        ("original_1f1b_ms", "Original Alpa + 1F1B", ":"),
        ("original_zb_ms", "Original Alpa + ZeroBubble", "--"),
        ("dp_zb_ms", "Direct DP + ZeroBubble", "-"),
        ("exhaustive_zb_ms", "Exhaustive ZeroBubble minimum", "-."),
    ):
        latency.plot(LEVELS, [row[field] for row in selected], style, marker="o", label=label)
    first = selected[0]
    direction = "more" if first["direction"] == "increase_W_inside" else "less"
    latency.set_title(f"Selected window [{first['window_start']}, {first['window_end']}) "
                      f"with {direction} W inside")
    latency.set_ylabel("Simulated step latency (ms)")
    latency.legend(frameon=False)

    spread = [[row["capture_pct"] for row in sweeps if row["case"] == "held_out"
               and row["stress_pct"] == level and row["capture_pct"] is not None]
              for level in LEVELS]
    low = [min(values, default=math.nan) for values in spread]
    high = [max(values, default=math.nan) for values in spread]
    capture.fill_between(LEVELS, low, high, alpha=0.22, label="Held-out min–max")
    capture.plot(LEVELS, [row["capture_pct"] for row in selected], marker="o",
                 label="Selected case")
    capture.axhline(50, color="gray", linestyle="--", linewidth=1, label="Half the gain")
    capture.set_title("Available ZeroBubble gain captured")
    capture.set_ylabel("Gain captured (%)")
    capture.legend(frameon=False)
    for axis in (latency, capture):
        axis.set(xlabel="B/W stress (%)", xticks=LEVELS)
        axis.grid(axis="y", alpha=0.2)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    raw = args.snapshot.read_bytes()
    screen, sweeps, delay = run(json.loads(raw), hashlib.sha256(raw).hexdigest())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = [*sweeps, *delay, *screen]
    with (args.output_dir / "phase-stress.csv").open("w", newline="") as output:
        fields = list(dict.fromkeys(field for row in rows for field in row))
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write_plot(sweeps, args.output_dir / "phase-stress.png")


if __name__ == "__main__":
    main()
