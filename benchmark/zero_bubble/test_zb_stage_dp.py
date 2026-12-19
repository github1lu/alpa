"""Small exhaustive references for the bottleneck-enumeration DP."""
import importlib.util
from pathlib import Path
from random import Random
import unittest

path = Path(__file__).resolve().parents[2] / "alpa/pipeline_parallel/zb_stage_dp.py"
spec = importlib.util.spec_from_file_location("zb_stage_dp", path)
dp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dp)


def enumerate_plans(candidates, layers, devices, start=0):
    if start == layers and devices == 0:
        yield ()
    for stage in candidates:
        if stage.start != start or stage.devices > devices:
            continue
        for tail in enumerate_plans(candidates, layers, devices - stage.devices, stage.end):
            if len(tail) <= stage.limit:
                yield (stage, *tail)


class StageDPTest(unittest.TestCase):

    def test_matches_exhaustive_with_mesh_and_memory_constraints(self):
        rng = Random(184)
        for _ in range(8):
            n = 4
            candidates = [
                dp.Candidate(start, end, devices - 1, config, devices,
                             rng.randrange(n), *(rng.randint(1, 13) for _ in range(3)))
                for start in range(n) for end in range(start + 1, n + 1)
                for devices in (1, 2) for config in range(2)]
            plans = [p for p in enumerate_plans(candidates, n, 4) if len(p) >= 2]
            for batches in (4, 9):
                for alpha, weight in ((0., 0.), (0.5, 1.), (2., 4.)):
                    objective, plan = dp.solve(candidates, n, 4, batches, alpha, weight)
                    expected = min(dp.objective(p, batches, alpha, weight) for p in plans)
                    self.assertAlmostEqual(objective, expected)
                    self.assertIn(plan, plans)

    def test_rejects_single_stage_and_infeasible_prefix(self):
        stages = [dp.Candidate(0, 2, 1, 0, 2, 0, 1, 1, 1),
                  dp.Candidate(0, 1, 0, 0, 1, 0, 1, 1, 1),
                  dp.Candidate(1, 2, 0, 0, 1, 0, 1, 1, 1)]
        self.assertEqual(dp.solve(stages, 2, 2, 4, 2., 1.), (float("inf"), None))
