import itertools
import random
import unittest
from fractions import Fraction

from core.evidence_forest import Link, optimize, score


class SelectionTests(unittest.TestCase):
    def test_all_subsets(self):
        rng = random.Random(8881)
        for _ in range(180):
            n = rng.randrange(10)
            values = [rng.randrange(-6, 7) for _ in range(n)]
            links = []
            for i in range(n):
                if not i or rng.randrange(5) == 0:
                    links.append(None)
                    continue
                gain = rng.randrange(12)
                links.append(Link(rng.randrange(i), rng.randrange(-10, 2), rng.randrange(-10, 2),
                                  gain, rng.randrange(gain + 1)))
            forbidden = {i for i in range(n) if rng.randrange(7) == 0}
            cap = rng.randrange(6)
            for risk in (0, 1, Fraction(1, 2), Fraction(5, 3), 20):
                result = optimize(values, links, cap, blocked=forbidden, gamma=risk)
                expected = max((score(values, links, subset, gamma=risk), -len(subset),
                                sum(1 << j for j in subset), subset)
                               for k in range(cap + 1)
                               for subset in itertools.combinations(sorted(set(range(n)) - forbidden), k))
                self.assertEqual((expected[0], expected[-1]), (result.value, result.indices))

    def test_incomplete_or_uncertain_pair(self):
        links = [None, Link(0, -15, -4, 10, 9)]
        values = [10, -12]
        self.assertEqual((), optimize(values, links, 1).indices)
        self.assertEqual((0, 1), optimize(values, links, 2).indices)
        self.assertEqual((), optimize(values, links, 2, gamma=1).indices)
        self.assertEqual((), optimize(values, links, 2, blocked=[1]).indices)
        self.assertEqual(Fraction(7, 2), optimize(values, links, 2, gamma=Fraction(1, 2)).value)

    def test_global_erase_differs_from_edgewise(self):
        links = [None, Link(0, -1, -1, 5, 4), None, Link(2, -1, -1, 5, 4)]
        self.assertEqual((), optimize([-1]*4, links, 4, gamma=2).indices)
        self.assertEqual((0, 1, 2, 3), optimize([-1]*4, links, 4, gamma=1).indices)

    def test_rejects_forward_edges_and_malformed_inputs(self):
        for bad in ([Link(1, -1, -1, 5, 4), None], [None, Link(0, -1, -1, 1, 5)],
                    [None, Link(-1, -1, -1, 1, 1)], [None]):
            with self.assertRaises(ValueError):
                optimize([0, 1], bad, 1)
        for options in ({"blocked": [4]}, {"gamma": -1}, {"gamma": 0.5}):
            with self.assertRaises(ValueError):
                optimize([5], [None], 2, **options)
        self.assertEqual((1,), optimize([1, 1], [None, None], 1).indices)


if __name__ == "__main__":
    unittest.main()
