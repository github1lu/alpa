import unittest

from compare_zb_cost_models import dp, models
from placement_pool import enumerate_plans


class WindowAllowedTest(unittest.TestCase):

    def test_midpoint_and_terminal_stage_require_correct_neighbors(self):
        stages = [dp.Candidate(i, i+1, 0, config, 1, 3,
                               2+config, 1, 2)
                  for i in range(4) for config in range(2)]
        ref = models.CostModel("split_bubble", 1., .5)

        def allowed(left, stage, right, depth, index):
            if index == 0:
                return left is None and stage.config == 0
            if index == depth-1:
                return right is None and left.config != stage.config
            return left.config + stage.config + right.config == 1

        plans = [plan for plan in enumerate_plans(stages, 4, 4)
                 if all(allowed(plan[i-1] if i else None, s, plan[i+1] if i+1 < len(plan) else None,
                                len(plan), i)
                        for i, s in enumerate(plan))]
        expected = min(ref.score(p, 4) for p in plans)
        value, plan = models.solve(stages, 4, 4, 4, ref, window_allowed=allowed)
        self.assertIn(plan, plans)
        self.assertAlmostEqual(value, expected)
