import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from evaluate_partitions import evaluate, main, PROFILES


class PartitionTest(unittest.TestCase):

    def test_uniform(self):
        row = evaluate(PROFILES["uniform"], 4, 16)
        self.assertEqual(row["partitions"], 165)
        self.assertEqual(row["alpa_cuts"], (3, 6, 9))
        self.assertEqual(row["time_1f1b"], 3 * 3 * (16 + 3))
        self.assertEqual(row["time_zb"], 156)
        self.assertEqual(row["zb_throughput_fraction"], 1)

    def test_single_partition(self):
        # One microbatch: F0 -> transfer -> F1 -> B1, then W1 overlaps
        # the return transfer and BW0. Both schedules use the same costs.
        row = evaluate([(1, 2, 3), (4, 5, 6)], 2, 1, transfer=2,
                       split_overhead=3)
        self.assertEqual(row["time_1f1b"], 25)
        self.assertEqual(row["time_zb"], 12 + max(9, 2 + 5))
        self.assertEqual(row["zb_latency_gap_pct"], 0)

    def test_unique_objective_miss(self):
        # Peaks are 19 and 20. Minimizing peak favors the slower ZB cut.
        row = evaluate([(5, 1, 5), (5, 3, 1), (6, 3, 1)], 2, 4)
        self.assertEqual(row["alpa_cuts"], (1,))
        self.assertEqual(row["best_zb_cuts"], (2,))
        self.assertEqual(row["alpa_prediction"], 30 + 3 * 19)
        self.assertEqual(row["best_zb_at_min_peak"], 83)
        self.assertEqual(row["time_zb"], 83)
        self.assertEqual(row["best_zb_time"], 80)
        self.assertAlmostEqual(row["zb_latency_gap_pct"], 3.75)
        self.assertAlmostEqual(row["zb_throughput_fraction"], 80 / 83)
        self.assertAlmostEqual(row["speedup_vs_1f1b"], 87 / 83)

    def test_tie(self):
        row = evaluate(PROFILES["heavy_ends"], 3, 4)
        self.assertEqual(row["alpa_cuts"], (4, 10))
        self.assertGreater(row["time_zb"], row["best_zb_time"])
        self.assertEqual(row["best_zb_at_min_peak"], row["best_zb_time"])

    def test_invalid(self):
        for costs in [(1, 2), (1, -1, 3), (1, 2, float("nan"))]:
            with self.assertRaises(ValueError):
                evaluate([costs] * 2, 2, 4)
        for depth in [1, 5]:
            with self.assertRaises(ValueError):
                evaluate(PROFILES["skewed"], depth, 4)

    def test_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "layers.csv"
            source.write_text("F,B,W\n5,1,5\n5,3,1\n6,3,1\n")
            output = Path(tmp) / "results.csv"
            with patch.object(sys, "argv", ["evaluate_partitions.py",
                                           "--layers", str(source), "--stages", "2",
                                           "--microbatches", "4", "--output", str(output)]):
                main()
            with output.open() as stream:
                row, = csv.DictReader(stream)
            self.assertEqual(row["profile"], source.name)
            self.assertEqual(float(row["time_zb"]), 83)

    def test_native(self):
        try:
            import alpa.pipeline_parallel.stage_construction
        except ImportError as exc:
            self.skipTest(str(exc))
        for layers in PROFILES.values():
            result = evaluate(layers, 3, 4)
            native = evaluate(layers, 3, 4, native=True)
            for key in ("alpa_cuts", "alpa_prediction", "time_1f1b", "time_zb"):
                self.assertEqual(result[key], native[key])
