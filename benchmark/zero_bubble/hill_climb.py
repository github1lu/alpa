"""Compare greedy boundary moves against exhaustive ZeroBubble partition replay."""
import csv
import itertools
import sys
from functools import lru_cache

from evaluate import simulate_stages
from evaluate_partitions import PROFILES, evaluate, stage_costs


def climb(layers, start, batches):
    @lru_cache(None)
    def score(cuts):
        metrics, _ = simulate_stages(stage_costs(layers, cuts), batches, 0.,
                                    True, integrated=True)
        return metrics["time"]

    cuts = start
    moves = 0
    while True:
        neighbors = [cuts]
        bounds = (0,) + cuts + (len(layers),)
        for index, cut in enumerate(cuts):
            for value in (cut - 1, cut + 1):
                if bounds[index] < value < bounds[index + 2]:
                    neighbors.append(cuts[:index] + (value,) + cuts[index + 1:])
        best = min(neighbors, key=score)
        if best == cuts:
            return cuts, score(cuts), moves
        cuts = best
        moves += 1


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("profile", "stages", "microbatches", "start", "finish",
                     "initial_time", "final_time", "optimal_time", "moves"))
    for profile, stages, batches in itertools.product(PROFILES, (2, 3, 4), (4, 8, 16)):
        layers = PROFILES[profile]
        reference = evaluate(layers, stages, batches)
        cuts, elapsed, moves = climb(layers, reference["alpa_cuts"], batches)
        assert reference["best_zb_time"] <= elapsed <= reference["time_zb"]
        writer.writerow((profile, stages, batches, reference["alpa_cuts"], cuts,
                         reference["time_zb"], elapsed, reference["best_zb_time"], moves))


if __name__ == "__main__":
    main()
