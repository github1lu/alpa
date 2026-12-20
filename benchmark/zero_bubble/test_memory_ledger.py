"""Unit checks for storage identity and explicit release ordering."""
import unittest

from memory_ledger import Event, replay


class MemoryLedgerTest(unittest.TestCase):

    def test_alias_and_async_use_survive_logical_release(self):
        events = [Event(0, "gpu0", "allocate", "x", size=32, category="activation"),
                  Event(1, "gpu0", "retain", "out", "x"),
                  Event(2, "gpu0", "retain", "send", "out"),
                  Event(3, "gpu0", "release", "x"),
                  Event(3, "gpu0", "release", "out"),
                  Event(3, "gpu0", "allocate", "x", size=16, category="scratch"),
                  Event(4, "gpu0", "release", "send"),
                  Event(4, "gpu0", "release", "x")]
        result = replay(events, capture=True)
        self.assertEqual(result["snapshots"], [32, 32, 32, 32, 32, 48, 16, 0])
        self.assertEqual(result["devices"]["gpu0"], dict(
            peak_bytes=48, final_bytes=0, peak_event=5,
            peak_categories={"activation": 32, "scratch": 16}))

    def test_equal_timestamps_follow_explicit_order(self):
        alloc_x = Event(0, "gpu0", "allocate", "x", size=8)
        free_x = Event(1, "gpu0", "release", "x")
        alloc_y = Event(1, "gpu0", "allocate", "y", size=8)
        self.assertEqual(replay([alloc_x, free_x, alloc_y])["devices"]["gpu0"]["peak_bytes"], 8)
        self.assertEqual(replay([alloc_x, alloc_y, free_x])["devices"]["gpu0"]["peak_bytes"], 16)

    def test_unknown_handles_and_backwards_time_fail(self):
        with self.assertRaisesRegex(ValueError, "Unknown handle"):
            replay([Event(0, "gpu1", "release", "unallocated")])
        with self.assertRaisesRegex(ValueError, "nondecreasing"):
            replay([Event(1, "gpu0", "allocate", "x", size=1), Event(0, "gpu0", "release", "x")])
