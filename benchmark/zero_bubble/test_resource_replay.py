import unittest

from resource_replay import Task, replay_links, schedule


class ResourceReplayTest(unittest.TestCase):

    def test_delayed_earlier_frontier_entry_can_lose_a_resource_tie(self):
        tasks = {"x": Task(2., (), ("link", 0)),
                 "z": Task(1., (), ("link", 0)),
                 "y": Task(1., ("t",), ("link", 0)),
                 "t": Task(.5, ())}
        trace = schedule(tasks)
        self.assertEqual(trace, {"t": (0., .5), "x": (0., 2.),
                                 "y": (2., 3.), "z": (3., 4.)})

    def test_bidirectional_single_batch_timing(self):
        costs = [(3., 0., 7.), (2., 4., 1.)]
        elapsed, timeline = replay_links(costs, 1, [(2., 5.)], [(0, 0)])
        self.assertEqual(elapsed, 23.)
        self.assertEqual(timeline["link", 0, 0, 0], (3., 5.))
        self.assertEqual(timeline["link", 0, 1, 0], (11., 16.))

    def test_cycle_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "cyclic"):
            schedule({"a": Task(1., ("b",)), "b": Task(1., ("a",))})
