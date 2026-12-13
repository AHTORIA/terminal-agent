"""Failure-sensitive invariants of the revision-to-answer transfer."""
import random
import unittest

from core.admission import Version, choose


class AdmissionTests(unittest.TestCase):
    def test_no_backfill_when_the_relevant_fact_expires(self):
        rows = [Version(9, 1, 3), Version(5, 1, None)]
        self.assertEqual(0, choose(rows, [], 3))
        self.assertIsNone(choose(rows, [], 4))
        self.assertEqual(1, choose(rows, [], 4, policy="filter"))

    def test_transport_or_abstention_but_not_resurrection(self):
        rows = [Version(9, 1), Version(4, 2), Version(3, 3, 5), Version(8, 4)]
        edges = [(0, 1), (1, 2)]
        self.assertEqual(2, choose(rows, edges, 4))
        self.assertIsNone(choose(rows, edges, 6))
        self.assertEqual(0, choose(rows, edges, 6, historical=True))
        self.assertIsNone(choose(rows, edges, 4, policy="stop"))
        self.assertEqual(3, choose(rows, edges, 4, policy="filter"))

    def test_unrelated_lower_scoring_siblings_cannot_take_over(self):
        randomizer = random.Random(904)
        for _ in range(100):
            rows = [Version(1, 0), Version(-1, 2)]
            extras = [Version(randomizer.uniform(0, 0.99), 1) for _ in range(randomizer.randint(1, 60))]
            self.assertEqual(1, choose(rows + extras, [(0, 1)], 2))

    def test_invalid_inputs_and_ties(self):
        self.assertIsNone(choose([], [], 2))
        self.assertEqual(0, choose([Version(.5, 1), Version(.5, 1)], [], 1))
        with self.assertRaises(ValueError):
            choose([Version(.5, 2)], [], 1)
        with self.assertRaises(ValueError):
            choose([Version(float("nan"), 1)], [], 2)
        with self.assertRaises(ValueError):
            choose([Version(1, 1)], [(0, 0)], 1)
