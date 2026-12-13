"""Exhaustive checks on small alphabets and intervention panels."""
from itertools import product
import random
import unittest

from core.transitions import ActionTimeline, compose, unanimous, update_map


class TemporalTests(unittest.TestCase):
    def test_extreme_references_block(self):
        self.assertEqual(unanimous([[2, 1], [1, 4]]), (None, 0))
        self.assertEqual(unanimous([[2, 1], [10, 9.5]], .5), (None, .5))
        self.assertEqual(unanimous([[2, 1], [10, 9.5]], .49), (0, .5))
        self.assertEqual(update_map([[1., 2., 3.], [5., 1., 6.]]), (2, 2, 2))
        self.assertEqual(update_map([[2., 2., 1.]]), (0, 1, 2))
        for data in ([], [[1]], [[2, 1], [1, 3, 1]], [[0., float("inf")]], [[float("nan"), 1]]):
            with self.assertRaises(ValueError):
                unanimous(data)

    def test_exhaustive_transducer_and_suffix(self):
        identity = (0, 1)
        alphabet = list(product(range(2), repeat=2))
        for length in range(6):
            for seq in product(alphabet, repeat=length):
                tree = ActionTimeline(2, seq)
                self.compare(seq, tree)
                for i in range(length):
                    tree.revoke(i)
                    self.compare(seq[:i] + (identity,) + seq[i+1:], tree)
                    tree.replace(i, seq[i])

    def compare(self, seq, tree):
        def full(s):
            final = list(tree.identity)
            for item in s:
                final = [item[x] for x in final]
            return tuple(final)
        self.assertEqual(full(seq), tree.table)
        start = max((i for i in range(len(seq)) if len(set(full(seq[i:]))) == 1), default=None)
        self.assertEqual(tree.independent_suffix(), start)

    def test_partial_merges_and_correctable_latest_event(self):
        tree = ActionTimeline(3, [(0, 0, 2), (0, 1, 0), (0, 2, 1)])
        self.assertEqual(tree.groups(), {0: (0, 1, 2)})
        self.assertEqual(tree.independent_suffix(), 0)
        tree.revoke(0)
        self.assertEqual(tree.groups(), {0: (0, 2), 2: (1,)})
        self.assertIsNone(tree.independent_suffix())
        tree.replace(2, (2, 2, 2))
        self.assertEqual(tree.independent_suffix(), 2)
        tree.revoke(2)
        self.assertEqual(tree.table, (0, 1, 0))

    def test_finite_three_way_composition(self):
        rng = random.Random(81)
        for _ in range(60):
            maps = [tuple(rng.randrange(4) for _ in range(4)) for _ in range(21)]
            t = ActionTimeline(4, maps)
            self.compare(maps, t)
            for _ in range(5):
                pos = rng.randrange(21)
                t.revoke(pos)
                maps[pos] = (0, 1, 2, 3)
                self.compare(maps, t)
        with self.assertRaises(IndexError):
            t.revoke(-1)
        with self.assertRaises(ValueError):
            t.replace(1, (0, 1, 1, -1))
        with self.assertRaises(ValueError):
            compose((1, 0), (0, 1, 2))


if __name__ == "__main__":
    unittest.main()
