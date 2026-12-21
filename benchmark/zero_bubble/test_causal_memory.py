import unittest

from causal_memory import Storage, peak_bound


class CausalMemoryTest(unittest.TestCase):

    def test_independent_intervals_can_overlap(self):
        parents = {"alloc_a": (), "free_a": ("alloc_a",),
                   "alloc_b": (), "free_b": ("alloc_b",)}
        storage = [Storage("gpu0", 40, "alloc_a", "free_a"),
                   Storage("gpu0", 60, "alloc_b", "free_b")]
        self.assertEqual(peak_bound(parents, storage)["gpu0"], (100, {"alloc_a", "alloc_b"}))
        parents["alloc_b"] = ("free_a",)
        self.assertEqual(peak_bound(parents, storage)["gpu0"],
                         (60, {"alloc_a", "free_a", "alloc_b"}))

    def test_cross_device_dependencies_can_constrain_liveness(self):
        parents = {0: (), 1: (0,), 2: (1,), 3: (2,), 4: (3,), 5: (4,)}
        storage = [Storage("gpu0", 80, 0, 2), Storage("gpu1", 140, 1, 4),
                   Storage("gpu0", 50, 3, 5)]
        bounds = peak_bound(parents, storage)
        self.assertEqual(bounds["gpu0"][0], 80)
        self.assertEqual(bounds["gpu1"][0], 140)

    def test_unordered_release_fails(self):
        with self.assertRaisesRegex(ValueError, "causally"):
            peak_bound({0: (), 1: ()}, [Storage("gpu0", 10, 0, 1)])
