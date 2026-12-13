import itertools
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qpp import aggregate, compare, endpoints, matrix, signals


class ConfidenceTests(unittest.TestCase):
    def test_signals(self):
        vec = signals([4, 3, 2, 1, 0])
        self.assertEqual(vec["Gap5"], 4)
        self.assertEqual(vec["Gap2"], 1)
        self.assertAlmostEqual(vec["LSMV"], 4 * math.sqrt(2))
        self.assertAlmostEqual(vec["NQC"], math.sqrt(2) / 2)
        self.assertEqual(vec["MaxIterativeVariance"], 2)
        self.assertEqual(signals([0] * 5)["NQC"], 0)
        self.assertAlmostEqual(signals([2, 1, 0, -1, -2])["NQC"], math.sqrt(2) / 1.2)
        with self.assertRaises(ValueError):
            signals([1, 3, 4, 2, 3])

    def test_targets_are_not_interchangeable(self):
        tags = {"a": {"indices": [], "kind": "abstention", "invalid": {}},
                "b": {"indices": [1, 2], "kind": "temporal reasoning", "invalid": {}},
                "c": {"indices": [3], "kind": "user modeling", "invalid": {"seed": 2}}}
        out = endpoints(tags, {"a": [0], "b": [1], "c": [4]})
        self.assertEqual(out["answerable"], {"a": False, "b": True, "c": True})
        self.assertEqual(out["any_visible_evidence_hit"], {"a": False, "b": True, "c": False})
        self.assertEqual(out["all_hit_among_fully_visible_answerable"], {"b": False})

    def test_matrices_against_rank_sum(self):
        labels = {0: 0, 1: 1, 2: 0, 3: 1}
        people = {0: "A", 1: "A", 2: "B", 3: "B"}
        for values in itertools.product([0, .5, 1], repeat=4):
            scores = dict(enumerate(values))
            pos_rank_sum = sum(1 + sum(t < values[k] for t in values) +
                               .5 * (values.count(values[k]) - 1) for k in (1, 3))
            self.assertEqual(aggregate(matrix(labels, scores, people))["auroc"], (pos_rank_sum - 3) / 4)

    def test_shared_bootstrap_draws(self):
        labels = {0: 0, 1: 1, 2: 0, 3: 1}
        people = {0: "A", 1: "A", 2: "B", 3: "B"}
        a = matrix(labels, {k: .5 for k in labels}, people)
        b = matrix(labels, labels, people)
        result = compare({"MaxScore": a, "Gap5": b, "LSMV": a}, draws=200)
        self.assertEqual(result["Gap5_minus_MaxScore"]["ci95"], [.5, .5])
        self.assertEqual(result["LSMV_minus_MaxScore"]["ci95"], [0, 0])


if __name__ == "__main__":
    unittest.main()
