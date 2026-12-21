"""Independent checks for the boundary-aware CPU experiment."""
import random
import unittest

from compare_zb_cost_models import dp, models
from evaluate import simulate_stages
from placement_pool import enumerate_plans


class BoundaryPenaltyTest(unittest.TestCase):

    def test_pairwise_dp_matches_exhaustive(self):
        rng = random.Random(312)
        n, devices, m = 4, 4, 4
        for _ in range(8):
            stages = [
                dp.Candidate(start, end, mesh - 1, config, mesh, rng.randrange(n),
                             rng.randrange(1, 9), rng.randrange(1, 9) if start else 0,
                             rng.randrange(1, 9))
                for start in range(n) for end in range(start + 1, n + 1)
                for mesh in (1, 2) for config in (0, 1)]

            def penalty(left, right):
                return (left.config != right.config) * (2 + left.end) + abs(left.mesh - right.mesh)

            plans = [plan for plan in enumerate_plans(stages, n, devices) if len(plan) >= 2]
            for model in (models.CostModel("split_bubble", 1., 1.),
                          models.CostModel("critical", .5, 1.)):
                score, chosen = models.solve(stages, n, devices, m, model, boundary_penalty=penalty)
                expected = min(model.score(plan, m) + sum(penalty(a, b) for a, b in zip(plan, plan[1:]))
                               for plan in plans)
                self.assertAlmostEqual(score, expected)
                self.assertIn(chosen, plans)

    def test_directional_delays_are_charged_on_the_right_edge(self):
        stages = [(3., 0., 7.), (2., 4., 1.)]
        base, trace = simulate_stages(stages, 1, 0., True, integrated=True)
        extra, shifted = simulate_stages(stages, 1, 0., True, integrated=True,
                                         edge_transfers=[(2., 5.)])
        index = lambda events: {(i, op): start for i, _, op, start, _ in events}
        original, delayed = index(trace), index(shifted)
        self.assertEqual(delayed[1, "F"] - original[1, "F"], 2.)
        self.assertEqual(delayed[0, "BW"] - original[0, "BW"], 7.)
        self.assertEqual(extra["time"] - base["time"], 7.)
        scalar, _ = simulate_stages(stages, 1, 2., True, integrated=True)
        symmetric, _ = simulate_stages(stages, 1, 0., True, integrated=True,
                                        edge_transfers=[(2., 2.)])
        self.assertEqual(scalar, symmetric)
