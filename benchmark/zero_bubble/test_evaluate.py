import unittest

from evaluate import baseline_orders, simulate


class PipelineTest(unittest.TestCase):

    def test_balanced_baseline(self):
        for n in range(1, 9):
            for m in (1, 3, 16):
                stats, _ = simulate(n, m, (1, 1, 1), 0, False)
                self.assertEqual(stats["time"], 3 * (m + n - 1))
                self.assertEqual(stats["peak_live_batches"], min(n, m))

    def test_dependencies(self):
        for split in (False, True):
            for n, m in [(1, 5), (4, 1), (4, 16)]:
                stats, trace = simulate(n, m, (2, 3, 1), .5, split,
                                        match_peak=True)
                self.assertLessEqual(stats["peak_live_batches"], n)
                ends = {}
                free = [0] * n
                for i, batch, op, start, end in trace:
                    self.assertGreaterEqual(start, free[i])
                    self.assertNotIn((i, batch, op), ends)
                    if op == "F" and i:
                        self.assertGreaterEqual(start, ends[i-1, batch, "F"] + .5)
                    if op in ("B", "BW"):
                        self.assertGreaterEqual(start, ends[i, batch, "F"])
                        if i < n-1:
                            self.assertGreaterEqual(start, ends[i+1, batch, op] + .5)
                    if op == "W":
                        self.assertGreaterEqual(start, ends[i, batch, "B"])
                    free[i] = ends[i, batch, op] = end
                self.assertEqual(len(ends), n * m * (3 if split else 2))

    def test_split(self):
        stats, _ = simulate(4, 16, (1, 1, 1), 0, True)
        self.assertEqual(stats["time"], 51)
        self.assertEqual(stats["peak_live_batches"], 16)

    def test_native_order(self):
        try:
            import alpa.pipeline_parallel.schedules
        except ImportError as exc:
            self.skipTest(str(exc))
        for n, m in [(1, 4), (4, 2), (4, 16)]:
            self.assertEqual(baseline_orders(n, m), baseline_orders(n, m, True))


class RuntimeTest(unittest.TestCase):

    def test_slowdown(self):
        from benchmark_runtime import summarize, compare
        base = summarize("1f1b", "1f1b", [1, 2, 3], 100, 16)
        other = summarize("zero_bubble", "zero_bubble", [2, 2.5, 3], 110, 16)
        self.assertEqual(compare(base, other),
                         dict(speedup=0.8, latency_change_percent=25))
        for status in ("unsupported", "failed", "timeout"):
            self.assertIsNone(compare(base, dict(status=status)))

    def test_invalid_measurements(self):
        from benchmark_runtime import summarize
        with self.assertRaises(ValueError):
            summarize("zero_bubble", "1f1b", [1], 100, 16)
        for times in ([], [-1], [float("nan")]):
            with self.assertRaises(ValueError):
                summarize("1f1b", "1f1b", times, 100, 16)

    def test_split_overhead_can_reverse_speedup(self):
        def elapsed(split, overhead):
            return simulate(4, 16, (1, 1, 1), 0, split, match_peak=True,
                            split_overhead=overhead)[0]["time"]

        self.assertLess(elapsed(True, 0), elapsed(False, 0))
        self.assertGreater(elapsed(True, .5), elapsed(False, .5))
        self.assertEqual(elapsed(False, .5), elapsed(False, 0))
