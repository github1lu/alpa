"""Exercise the real schedule adapter at the CPU-only emitter boundary."""
from functools import cached_property
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

from compare_zb_cost_models import load_module
from study_joint_placement import joint, model, scheduler, w_memory


def load_schedule_adapter():
    stub_modules = {
        "numpy": ModuleType("numpy"),
        "alpa.pipeline_parallel.computation": ModuleType("computation"),
        "alpa.pipeline_parallel.zero_bubble": scheduler,
        "alpa.pipeline_parallel.zb_joint": joint,
        "alpa.util": ModuleType("util"),
    }
    stub_modules["alpa.pipeline_parallel.computation"].PipelineComputation = object
    stub_modules["alpa.util"].cached_property = cached_property
    stub_modules["alpa.util"].OrderedSet = set
    with patch.dict(sys.modules, stub_modules):
        return load_module("schedules")


class JointHandoffTest(unittest.TestCase):
    def setUp(self):
        self.adapter = load_schedule_adapter()
        self.problem = model("A", ((10, 0, 1), (1, 1, 6)), 2, ((0, 0),), tail=(1, 1))
        self.dependency = joint.linear_dependency(2)
        for row in self.dependency:
            row.extend((0, 0))
        self.dependency.extend([[0] * 7 for _ in range(2)])
        self.placement = {5: 0, 6: 1}

    def schedule(self, order=None, name="zero_bubble"):
        with patch.dict(sys.modules, {"alpa.pipeline_parallel.zb_joint": joint}):
            return self.adapter.create_pipeline_schedule(
                name, self.dependency, (object(), object()), self.placement, 2,
                joint_order=order)

    def test_default_and_round_trip(self):
        expected = scheduler.schedule_tasks(2, 2, self.dependency, self.placement)
        self.assertEqual(self.schedule().schedules, expected)
        pair = {"A": self.problem, "B": model("B", ((5, 0, 1), (2, 2, 8)), 2,
                                             ((0, 0),), tail=(1, 1))}
        winner = joint.select_compiler_pair(pair, 64)
        self.assertEqual(winner.placement, "A")
        self.assertEqual(winner.execution.time, 29)
        serialized = {"placement": winner.placement, "order": winner.order}
        mesh_runs = [[], []]
        for row in self.schedule(serialized["order"]).schedules:
            for mesh, encoded in enumerate(row):
                if encoded is not None:
                    batch, stage = encoded
                    mesh_runs[mesh].append((*pair[serialized["placement"]].stage_ids[stage],
                                            batch))
        self.assertEqual(tuple(tuple(s[:-1]) for s in mesh_runs), winner.order)
        self.assertEqual([s[-1][1] for s in mesh_runs], ["U", "U"])
        self.assertNotEqual(winner.order, self.problem.existing_order)
        self.assertEqual(self.schedule(winner.order).schedules,
                         self.schedule(winner.order).schedules)

    def test_placement_move_starts_at_destination_order(self):
        origin = self.problem
        dest = model("B", ((5, 0, 1), (2, 2, 8)), 2, ((0, 0),), tail=(1, 1))
        result = joint.search({"A": origin, "B": dest}, {"A": ("B",), "B": ("A",)},
                              ("A",), budget=2)
        self.assertEqual([(s.placement, s.order) for s in result.scores],
                         [("A", origin.existing_order), ("B", dest.existing_order)])

    def test_adjacent_weight_task_can_read_the_incoming_gradient(self):
        depth = 3
        dependency = joint.linear_dependency(depth)
        labels = joint.stage_labels(depth)
        dependency[labels.index((1, "W"))][labels.index((2, "B"))] = 1
        graph = joint.build_problem("shared", ((1, 1, 1),) * depth, 2,
                                    ((0, 0), (0, 3)), scheduler.schedule_tasks,
                                    dependency=dependency)
        execution = joint.evaluate(graph, graph.existing_order, materialize_ticks=True)
        parent, child = (2, "B", 0), (1, "W", 0)
        self.assertEqual(execution.parents[child][parent], 3)
        self.assertGreaterEqual(execution.trace[child][0], execution.trace[parent][1] + 3)

    def test_adjacent_weight_task_can_read_the_incoming_activation(self):
        depth = 2
        dependency = joint.linear_dependency(depth)
        labels = joint.stage_labels(depth)
        dependency[labels.index((1, "W"))][labels.index((0, "F"))] = 1
        graph = joint.build_problem("activation", ((1, 1, 1),) * depth, 2,
                                    ((3, 0),), scheduler.schedule_tasks,
                                    dependency=dependency)
        run = joint.evaluate(graph, graph.existing_order, materialize_ticks=True)
        parent, child = (0, "F", 0), (1, "W", 0)
        self.assertEqual(run.parents[child][parent], 3)
        self.assertGreaterEqual(run.trace[child][0], run.trace[parent][1] + 3)

    def test_bad_order_and_unsupported_graph_are_distinct(self):
        bad = (self.problem.existing_order[0][:-1], self.problem.existing_order[1])
        with self.assertRaises(joint.InvalidOrder):
            self.schedule(bad)
        with self.assertRaises(ValueError):
            self.schedule(self.problem.existing_order, "1f1b")
        self.dependency[0][5] = 1
        with self.assertRaises(joint.UnsupportedGraph):
            self.schedule(self.problem.existing_order)
        blocked = model("blocked", ((1, 0, 10), (1, 1, 9)), 2, ((0, 0),),
                        memory=w_memory(8, 0))
        with self.assertRaises(joint.NoFeasiblePair):
            joint.select_compiler_pair({"blocked": blocked}, 64)


if __name__ == "__main__":
    unittest.main()
