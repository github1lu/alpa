"""Retrospective constant-delay calibration against archived ZeroBubble medians."""
import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
from statistics import mean, median

from evaluate import simulate_stages

DELAYS_MS = (0., .125, .25, .5, .75, 1., 1.5, 2., 3.)


def calibrate(timings, pool):
    train = [row for row in timings if row["cohort"] == "Dec19 initial"]
    held = [row for row in timings if row["cohort"].startswith("Dec20")]
    if not train or not held:
        raise ValueError("Expected Dec19 initial and Dec20 archived timings")
    trials = []
    for delay in DELAYS_MS:
        examples = []
        for row in train + held:
            predicted, _ = simulate_stages(pool[row["id"]]["phase_seconds"], 4, delay / 1000.,
                                           True, integrated=True)
            examples.append(dict(cohort=row["cohort"], plan=row["id"],
                                 actual_ms=float(row["gpu_ms"]), replay_ms=predicted["time"] * 1000))
        offset = median(row["actual_ms"] - row["replay_ms"] for row in examples[:len(train)])
        for row in examples:
            row["residual_ms"] = row["actual_ms"] - row["replay_ms"] - offset
        later = examples[len(train):]
        agreement = {}
        for cohort in dict.fromkeys(row["cohort"] for row in later):
            pairs = list(combinations([row for row in later if row["cohort"] == cohort], 2))
            agreement[cohort] = sum((a["actual_ms"] - b["actual_ms"]) *
                                    (a["replay_ms"] - b["replay_ms"]) > 0 for a, b in pairs)
        trials.append(dict(delay_ms=delay, offset_ms=offset,
                           train_mae_ms=mean(abs(r["residual_ms"]) for r in examples[:len(train)]),
                           later_mae_ms=mean(abs(r["residual_ms"]) for r in later),
                           later_agreement=agreement, predictions=examples))
    chosen = min(trials, key=lambda row: row["train_mae_ms"])
    return dict(score="median residual offset plus constant delay, train-only MAE selection",
                chosen=chosen, baseline=trials[0], trials=trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timings", type=Path)
    parser.add_argument("pool", type=Path)
    args = parser.parse_args()
    with args.timings.open() as stream:
        rows = list(csv.DictReader(stream))
    print(json.dumps(calibrate(rows, json.loads(args.pool.read_text())["plans"]), indent=2))


if __name__ == "__main__":
    main()
