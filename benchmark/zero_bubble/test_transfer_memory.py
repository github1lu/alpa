import unittest

from replay_memory import StageMemory
from resource_replay import replay_links
from transfer_memory import replay_transfer_memory, transfer_intervals


class TransferMemoryTest(unittest.TestCase):
    def test_sender_and_receiver_interval_endpoints(self):
        timeline = {("compute", 0, "F", 0): (0., 1.),
                    ("link", 0, 0, 0): (3., 5.),
                    ("compute", 1, "F", 0): (6., 7.)}
        self.assertEqual(list(transfer_intervals(timeline, [(32, 0)])),
                         [("0", "send:0:0:0", 1., 5., 32, "send"),
                          ("1", "recv:0:0:0", 3., 7., 32, "recv")])

    def test_simultaneous_compute_and_transfer_preserve_staging(self):
        _, timeline = replay_links([(3., 0., 7.), (2., 4., 1.)], 1, [(2., 5.)],
                                   [("lane", "lane")])
        model = StageMemory(100, 5, 5, 0, 0, 0, 0, 0)
        measured = replay_transfer_memory(timeline, [model, model], [(20, 50)])
        self.assertEqual(measured["0"]["peak_bytes"], 160)
        # The 20-byte F receive dies at t=7. The 50-byte B send
        # starts at t=11 and overlaps the original 10 activation bytes
        # at that timestamp under the conservative tie convention.
        self.assertEqual(measured["1"]["peak_bytes"], 160)
        self.assertEqual([measured[x]["final_bytes"] for x in ("0", "1")], [100, 100])
