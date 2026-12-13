"""Offline, generated-array checks only. No local profiles or external labels needed."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from counterexample import paired_worlds, single_case
from dev_source import HASHES, REPO, checked_file, validate
from donors import compare
from tutorduel import I, J, losses, predict, replay, summarize


def synthetic(n, seed):
    rng = np.random.default_rng(seed)
    p = rng.uniform(.05, .95, (n, 12, len(I)))
    arr = np.full((n, 12, 6, 6), .5)
    arr[:, :, I, J], arr[:, :, J, I] = p, 1 - p
    return arr


def direct_score(target, forecast):
    terms = []
    for question in target:
        for k, (a, b) in enumerate(zip(I, J)):
            q = forecast[k]
            terms.append(question[a, b] * (1 - q) ** 2 + question[b, a] * q ** 2)
    return sum(terms) / len(terms)


class PublicFeedback(unittest.TestCase):
    def setUp(self):
        self.groups = np.array([0, 0, 1, 1, 1, 1])
        self.sample = synthetic(6, 1)
        self.target = synthetic(6, 2)
        self.counts = replay(self.sample, 100)
        self.prob = predict(self.counts)

    def test_exact_unidentifiability(self):
        rows = single_case()
        self.assertEqual([row["mean_positive"] for row in rows], ["2/9", "7/9"])
        for row in rows:
            self.assertEqual((row["mixed"], row["left_given_mixed"]), ("10/27", "4/5"))
        p = np.linspace(.001, .999, 999)
        cold, warm = paired_worlds(p)
        for row in (cold, warm):
            np.testing.assert_allclose(row[3], p, atol=1e-13)
        np.testing.assert_allclose(cold[2], warm[2], atol=1e-13)
        self.assertTrue((warm[0] > cold[0]).all() and (warm[1] > cold[1]).all())
        with self.assertRaises(ValueError):
            paired_worlds(np.array([1.]))

    def test_balanced_design_and_determinism(self):
        seen = self.counts + self.counts.transpose(0, 2, 1)
        self.assertTrue((seen.sum(axis=2) == 4).all())
        self.assertTrue((seen.max(axis=(1, 2)) == 1).all())
        self.assertTrue((self.counts.sum(axis=(1, 2)) == 12).all())
        np.testing.assert_array_equal(replay(self.sample, 100), self.counts)
        other = replay(synthetic(6, 7), 100)
        np.testing.assert_array_equal(seen, other + other.transpose(0, 2, 1))
        with self.assertRaises(ValueError):
            replay(np.concatenate([self.sample, self.target], axis=1), 100)

    def test_response_orientation(self):
        always_low = np.zeros_like(self.sample)
        always_low[:, :, I, J] = 1
        wins = replay(always_low, 11)
        self.assertTrue((wins[:, J, I] == 0).all())
        self.assertTrue((wins[:, I, J].sum(axis=1) == 12).all())

    def test_prefix_exclusion(self):
        changed = self.counts.copy()
        changed[0] = changed[0].T.copy()
        new = predict(changed)
        np.testing.assert_array_equal(new["pool"][0], self.prob["pool"][0])
        np.testing.assert_array_equal(new["own"][1:], self.prob["own"][1:])
        np.testing.assert_array_equal(new["blend"], (new["pool"] + new["own"]) / 2)

    def test_brute_force_brier_and_macro_weighting(self):
        d = losses(self.prob, self.target, self.groups)
        q = self.prob["own"]
        b = np.array([[direct_score(t, x) for x in q] for t in self.target])
        for i, typ in enumerate(self.groups):
            self.assertAlmostEqual(d["own"][i], b[i, i])
            self.assertAlmostEqual(d["coin"][i], .25)
            self.assertAlmostEqual(d["other"][i], np.delete(b[i], i).mean())
            donors = np.where((self.groups == typ) & (np.arange(len(q)) != i))[0]
            self.assertAlmostEqual(d["same_type"][i], b[i, donors].mean())
            self.assertAlmostEqual(d["other_type"][i], b[i, self.groups != typ].mean())
        macro = summarize([d], self.groups)["expected_brier_macro"]["own"]
        self.assertAlmostEqual(macro, (b.diagonal()[:2].mean() + b.diagonal()[2:].mean()) / 2)

    def test_matched_pool_direct_recalculation(self):
        expected = compare(self.counts, {"J": self.target}, self.groups, chunk=4)["J"]
        for i in range(len(self.groups)):
            bins = {k: [] for k in expected}
            for j in range(len(self.groups)):
                if i == j:
                    continue
                # Literal deletion and recomputation, independent of the broadcast algorithm.
                rest = np.delete(self.counts, [i, j], axis=0).sum(axis=0)
                pool = np.array([(1 + rest[a, b]) / (2 + rest[a, b] + rest[b, a])
                                 for a, b in zip(I, J)])
                group = "same_type" if self.groups[i] == self.groups[j] else "other_type"
                own = self.prob["own"]
                for key, pred in [("pool", pool), ("blend_own", (pool + own[i]) / 2),
                                  ("blend_donor", (pool + own[j]) / 2), ("blend_coin", (pool + .5) / 2)]:
                    bins[group, key].append(direct_score(self.target[i], pred))
            for key, values in bins.items():
                self.assertAlmostEqual(expected[key][i], np.mean(values))

    def test_protocol_guards(self):
        self.assertEqual(len(HASHES), 6)
        self.assertEqual({f for _, f in HASHES}, {"P.npy", "index.json", "qids.npy"})
        with patch("dev_source.urlopen") as net:
            with self.assertRaises(KeyError):
                checked_file(REPO, "L", "../test/P.npy", True)
            with self.assertRaises(ValueError):
                checked_file(REPO, "L", "P.npy", True)
            with tempfile.TemporaryDirectory() as base:
                cache = Path(base)
                path = cache / "v3.1L-index.json"
                path.write_bytes(b"damaged")
                with self.assertRaises(ValueError):
                    checked_file(cache, "L", "index.json", True)
                self.assertEqual(path.read_bytes(), b"damaged")
                with self.assertRaises(FileNotFoundError):
                    checked_file(cache, "J", "index.json", False)
            net.assert_not_called()

    def test_bad_roster_and_duplicate_questions(self):
        index = dict(n_arrivals=300, b=24, missing_prompts=0,
                     profiles=[f"T{i % 8}_sample" for i in range(300)])
        q = np.arange(7200).reshape(300, 24)
        p = np.full((300, 24, 6, 6), .5)
        self.assertEqual(len(validate(index, q, p)), 300)
        with self.assertRaises(ValueError):
            validate(index, q % 3600, p)
        p[3, 1, 0, 5] = .8
        with self.assertRaises(ValueError):
            validate(index, q, p)
        index["profiles"][0] = "X_wrong"
        with self.assertRaises(ValueError):
            validate(index, q, p)


if __name__ == "__main__":
    unittest.main()
