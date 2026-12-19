"""Check the training cost interface without a GPU or a running Ray cluster."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from alpa.parallel_plan import StagePlan
from alpa.pipeline_parallel import stage_profiling as profiling
from alpa.pipeline_parallel.stage_construction import AutoStageOption, training_dp
from alpa.shard_parallel import auto_sharding
from alpa.shard_parallel.phase_costs import PhaseCosts


def profile(*costs):
    result = profiling.StageProfileResult(len(costs), (), ())
    for i, cost in enumerate(costs):
        module = profiling.ModuleProfileResult(cost, 1, 0, (), (), (), (), (),
                                               (), (), 100)
        result.add_module_profile_result(i, module)
    return result


class PhaseCostTest(unittest.TestCase):

    def test_ilp(self):
        # Node 0 has two strategies. Nodes 1 and 2 each have one.
        empty = np.array([], dtype=np.int32)
        s, e, objective, _ = auto_sharding._call_solver_serialized_args(
            3, -1, np.array([2, 1, 1]), np.array([-1, -1, -1]),
            np.array([[0, 1], [1, 2]]), empty, np.zeros(3, dtype=np.int32),
            np.array([40., 2., 3., 5.]), np.array([0., 1., 1., 2.]),
            np.zeros(4), np.array([1., 4., 6.]), empty)
        np.testing.assert_array_equal(s, [1, 0, 0])
        np.testing.assert_array_equal(e, [1, 0])
        plan = StagePlan(0, (1, 2), 0, 0, None, s, objective,
                         auto_sharding.last_node_costs)
        costs = plan.get_ilp_phase_costs(["F", "B", "W"])
        self.assertEqual(costs, PhaseCosts(3, 8, 13))
        self.assertEqual(costs.total, objective)
        for labels in (["F"], ["F", "B", "?"]):
            with self.assertRaises(ValueError):
                plan.get_ilp_phase_costs(labels)
        old_plan = StagePlan(0, (1, 2), 0, 0, None, s, objective)
        with self.assertRaises(ValueError):
            old_plan.get_ilp_phase_costs(["F", "B", "W"])

    def test_individual_costs(self):
        profiles = {}
        for i, costs in enumerate([(1, 0, 4), (3, 2, 1), (4, 2, 5)]):
            p = profiles[i, 0, 0] = profile(10, 11)
            p.phase_costs = PhaseCosts(*costs)
        tables = profiling.get_phase_costs(profiles, (3, 3, 1, 2), "individual")
        self.assertEqual([t[1, 2, 0, 0] for t in tables], [7, 4, 6])
        self.assertEqual([t[0, 1, 0, 0] for t in tables], [20, 0, 22])
        self.assertTrue(np.isinf(tables.total[2, 0, 0, 0]))
        self.assertTrue(np.isinf(tables.total[0, 2, 0, 1]))
        profiles[1, 0, 0].phase_costs = None
        self.assertTrue(np.isinf(profiling.get_phase_costs(
            profiles, (3, 3, 1, 1), "individual").total[1, 2, 0, 0]))

    def test_unsplittable_candidate_keeps_original(self):
        index = (1, 1, 0, 0)
        profiles = {index: profile(5, 6)}
        with patch.object(profiling, "generate_stage_info",
                          side_effect=profiling.UnsplittableStage("no B")), \
             patch.object(profiling, "distributed_profile_on_mesh") as run, \
             self.assertLogs(profiling.logger, level="WARNING"):
            profiling._profile_phase_costs(
                [(index, None, None)], profiles, [None] * 4, {}, (), (),
                [None, None], None, [], 4, None, AutoStageOption())
            run.assert_not_called()
        total, _ = profiling.interpret_profile_result_training_2d(
            profiles, 2, 1, 1)
        phases = profiling.get_phase_costs(profiles, total.shape, "composition")
        self.assertEqual(total[index], 11)
        self.assertTrue(np.isinf(phases.total[index]))

    def test_dp_compatibility(self):
        first, last = (0, 0, 0, 0), (1, 1, 0, 0)
        mesh = SimpleNamespace(num_devices=2,
                               slice_profiling_submeshes=lambda *_: [mesh])
        stages = [(first, None, None), (last, None, None)]
        args = (mesh, [(1, 1)], [[None]], [SimpleNamespace(eqns=[])] * 4,
                {}, (), (), [None, None], None, 4, None, AutoStageOption())
        original = {first: profile(2, 4), last: profile(3, 5)}
        split = {last: profile(3, 2, 4)}
        with patch.object(profiling.global_config, "profile_with_whole_ray_cluster", False), \
             patch.object(profiling, "generate_training_stages_2d", return_value=stages), \
             patch.object(profiling, "generate_stage_info", return_value=object()), \
             patch.object(profiling, "distributed_profile_on_mesh",
                          side_effect=[original, original, split, original]) as run, \
             patch.object(np, "save"), patch.object(np, "savez") as save:
            legacy = profiling.get_compute_cost(*args)
            self.assertEqual(len(legacy), 2)
            self.assertEqual(run.call_count, 1)
            save.assert_not_called()
            total, limits, phases = profiling.get_compute_cost(
                *args, return_phase_costs=True)
            np.testing.assert_array_equal(total, legacy[0])
            np.testing.assert_array_equal(limits, legacy[1])
            self.assertEqual([t[first] for t in phases], [2, 0, 4])
            self.assertEqual([t[last] for t in phases], [3, 2, 4])
            self.assertEqual(phases.total[last], 9)
            self.assertEqual(total[last], 8)
            self.assertEqual(training_dp(2, 2, 4, [(1, 1)], 1, total, limits)[0],
                             6 + 4 * 8)
            self.assertEqual(set(save.call_args.kwargs),
                             {"overall", "forward", "backward", "weight"})
            # Enabling export alone retains the two-result API. Cached phase
            # results should avoid a second split compilation.
            args[-1].profile_fbw_costs = True
            self.assertEqual(len(profiling.get_compute_cost(*args)), 2)
            self.assertEqual(run.call_count, 4)


if __name__ == "__main__":
    unittest.main()
