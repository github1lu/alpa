"""Check new objective recurrences against complete small placement pools."""
import random
import unittest

from compare_zb_cost_models import dp, models
from test_zb_stage_dp import enumerate_plans


class CostModelTest(unittest.TestCase):

    def test_exact_against_enumeration(self):
        rng = random.Random(845)
        for _ in range(6):
            n = 4
            candidates = [
                dp.Candidate(i, j, mesh - 1, config, mesh, rng.randrange(n),
                             rng.randint(1, 9), rng.randint(1, 9) if i else 0,
                             rng.randint(1, 9))
                for i in range(n) for j in range(i + 1, n + 1)
                for mesh in (1, 2) for config in (0, 1)]
            plans = [p for p in enumerate_plans(candidates, n, 4) if len(p) >= 2]
            for model in (
                    models.CostModel("bubble", 2, 1),
                    models.CostModel("split_bubble", 2, 1),
                    models.CostModel("critical", .5),
                    models.CostModel("critical", 0, .5, combined_front=True),
                    models.CostModel("critical", 1, .5),
                    models.CostModel("critical", 1, .5, combined_front=True),
                    models.CostModel("adjacent", .5),
                    models.CostModel("adjacent", 1, .5),
                    models.CostModel("position", 2, 1, .5)):
                objective, plan = models.solve(candidates, n, 4, 4, model)
                self.assertIn(plan, plans)
                self.assertAlmostEqual(
                    objective, min(model.score(p, 4) for p in plans))

    def test_stage_zero_credit_and_edge(self):
        stages = [dp.Candidate(i, i + 1, 0, 0, 1, 4, *cost)
                  for i, cost in enumerate(((2, 0, 8), (3, 2, 5), (4, 5, 1)))]
        reference = models.CostModel("bubble", 2, 1)
        split = models.CostModel("split_bubble", 2, 1)
        self.assertEqual(reference.stage_cost(stages[0], 3, 0), 0)
        self.assertAlmostEqual(split.stage_cost(stages[0], 3, 0), 20 / 3)
        self.assertEqual(models.CostModel("critical", 1).critical(stages[0]), 2)
        self.assertEqual(
            models.CostModel("critical", 1, combined_front=True).critical(stages[0]), 10)
        backward = models.CostModel("adjacent", 0, 1)
        self.assertEqual(backward.edge_cost(stages[0], stages[1]), 0)
        self.assertEqual(backward.edge_cost(stages[1], stages[2]), 3)
