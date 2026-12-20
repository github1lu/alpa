"""Tiny split-task lifetimes checked against explicit hand-derived peaks."""
import unittest

from replay_memory import StageMemory, replay_memory


class ReplayMemoryTest(unittest.TestCase):
    def test_saved_buffers_can_be_freed_before_w(self):
        # This is a local phase sequence for a split stage. Its W tasks can
        # proceed only after B, and both backwards precede the W drain.
        trace = [(0, j, phase, i, i+1) for i, (j, phase) in enumerate(
            ((0, "F"), (0, "B"), (1, "F"), (1, "B"), (0, "W"), (1, "W")))]
        model = StageMemory(100, 24, 8, 4, 0, 0, 0, 0)
        legacy = replay_memory(trace, [model], count_proxy=True)["0"]
        split = replay_memory(trace, [model])["0"]
        self.assertEqual(legacy["peak_bytes"], 164)
        self.assertEqual(split["peak_bytes"], 148)
        self.assertEqual(split["final_bytes"], 100)

    def test_bridge_or_apply_can_exceed_the_proxy(self):
        trace = [(0, 0, "F", 0, 1), (0, 0, "B", 1, 2), (0, 0, "W", 2, 3)]
        model = StageMemory(100, 8, 8, 20, 0, 4, 0, 0)
        split = replay_memory(trace, [model])["0"]
        proxy = replay_memory(trace, [model], count_proxy=True)["0"]
        self.assertEqual(split["peak_bytes"], 140)
        self.assertEqual(proxy["peak_bytes"], 120)
        fused = [(0, 0, "F", 0, 1), (0, 0, "BW", 1, 2)]
        model = StageMemory(100, 8, 8, 99, 0, 4, 0, 75)
        split = replay_memory(fused, [model])["0"]
        self.assertEqual(split["peak_categories"], {"persistent": 100, "apply": 75})
        self.assertEqual(split["final_bytes"], 100)


    def test_instantaneous_backward_keeps_inputs_until_scratch_is_reserved(self):
        # One split stage, with instantaneous B and W in trace order.
        f = (0, 0, "F", 0, 1)
        b = (0, 0, "B", 1, 1)
        w = (0, 0, "W", 1, 1)
        model = StageMemory(100, 7, 8, 9, 0, 8, 4, 0)
        peak = replay_memory([f, b, w], [model])["0"]["peak_bytes"]
        self.assertEqual(peak, 132)  # persistent + both F inputs + bridge + B scratch

    def test_instantaneous_w_and_bw_keep_their_inputs_during_scratch(self):
        f = (0, 0, "F", 0, 1)
        b = (0, 0, "B", 1, 2)
        w = (0, 0, "W", 2, 2)
        model = StageMemory(100, 7, 8, 9, 0, 0, 20, 0)
        self.assertEqual(replay_memory([f, b, w], [model])["0"]["peak_bytes"], 137)
        bw = (0, 0, "BW", 1, 1)
        self.assertEqual(replay_memory([f, bw], [model])["0"]["peak_bytes"], 135)
