"""Exhaustive small-case oracle for R04 and its information boundary."""
from itertools import combinations
import random
import unittest

from pair_rank import Factorial, select, agenda, predict, build_requests


def value(subset, scores, weights):
    chosen = set(subset)
    edges = [i for i in weights if {i, i + 1} <= chosen]
    options = [sum(weights[i] for i in mask) for k in range(len(edges) + 1)
               for mask in combinations(edges, k) if all(i + 1 not in mask for i in mask)]
    return sum(scores[i] for i in chosen) + max(options)


class Coalitions(unittest.TestCase):
    def test_optimal(self):
        rng = random.Random(13)
        for n in range(1, 9):
            for _ in range(14):
                nodes = {i: rng.randrange(-5, 5) for i in range(n) if rng.uniform(0, 1) > .12}
                edges = {i: rng.randrange(1, 8) for i in nodes if i + 1 in nodes}
                for k in range(n + 2):
                    chosen = select(nodes, edges, k)
                    self.assertEqual(len(chosen), min(k, len(nodes)))
                    expect = max(value(row, nodes, edges) for row in combinations(nodes, len(chosen)))
                    self.assertEqual(value(chosen, nodes, edges), expect)
                    self.assertEqual(select(nodes, {}, k), tuple(sorted(sorted(nodes, key=lambda i: -nodes[i])[:k])))

    def test_substitution(self):
        self.assertAlmostEqual(Factorial(.7, .3, .2, .1).bonus(), .3)
        self.assertEqual(Factorial(.7, .75, .2, .6).bonus(), 0)
        self.assertEqual(Factorial(.7, .5, .6, .1).bonus(), 0)
        self.assertAlmostEqual(Factorial(.7, .6, .2, .5).bonus(), .1)
        with self.assertRaises(ValueError):
            select({1: 1., 3: 1.}, {1: .1}, 1)
        with self.assertRaises(ValueError):
            select({0: float("nan")}, {}, 1)

    def test_boundaries(self):
        texts = [f"message-{i}" for i in range(80)]
        sessions = [i // 8 for i in range(80)]
        speakers = [i % 2 for i in range(80)]
        p = agenda(list(range(12, 32)), sessions, speakers, list(map(len, texts)))
        self.assertFalse(set(p["edges"]) & {7, 15, 23, 31})
        self.assertGreater(len(p["swaps"]), 0)
        for i, a, b in p["swaps"]:
            self.assertEqual((speakers[i], speakers[i+1]), (speakers[a], speakers[b]))
            self.assertFalse({a, b} & set(p["unary"]))
        p["logits"] = [float((j * 3) % 7 - 3) for j in range(len(build_requests(p, texts)))]
        for hits in predict(p).values():
            self.assertEqual(len(set(hits)), 5)
            self.assertTrue(set(hits) <= set(p["unary"]))

    def test_no_foil(self):
        p = agenda([1, 0], [0, 0], ["l", "r"], [3, 4])
        p["logits"] = [0., 1., 2., 5.]
        self.assertEqual(p["swaps"], [])
        self.assertEqual(predict(p)["bounded"], [1, 0])


if __name__ == "__main__":
    unittest.main()
