import unittest

from causal_memory import ProjectedMemory, Storage, peak_bound


class ProjectedMemoryTest(unittest.TestCase):

    def test_paths_through_removed_nodes_are_preserved(self):
        parents = {"a": (), "b": ("a",), "c": ("b",), "d": ("c",),
                   "e": ("d",), "f": ("e",), "unrelated": ()}
        storage = [Storage("0", 5, "a", "c"), Storage("0", 7, "e", "f")]
        compiled = ProjectedMemory(parents, storage)
        self.assertEqual(compiled.graphs["0"], {"a": set(), "c": {"a"},
                                               "e": {"c"}, "f": {"e"}})
        value, witness = compiled.query([5, 7])["0"]
        self.assertEqual(value, 7)
        self.assertEqual(compiled.lift(witness), {"a", "b", "c", "d", "e"})
        self.assertEqual(compiled.query([9, 1])["0"][0],
                         peak_bound(parents, [Storage("0", 9, "a", "c"),
                                              Storage("0", 1, "e", "f")])["0"][0])
