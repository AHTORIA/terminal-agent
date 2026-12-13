"""No downloads or user examples. Only hand-built vectors and synthetic message keys."""
from __future__ import annotations

from dataclasses import replace
from itertools import permutations, product
from math import comb, prod
from pathlib import Path
import io
import os
import sys
import unittest
from unittest.mock import patch

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import audit
import candidate as a
import null_check
import order as b
import sources


def tiny_value(outcome):
    """Independent six-bit score table; a Fisher alarm cannot occur with n=2."""
    x, y, z = (sum(outcome[i:i+2]) for i in (0, 2, 4))
    recent = (y+1)/4
    all_p = (x+y+1)/6
    flip = abs(x-y) == 2
    # Marginal over a discrete path integrated with a uniform prior.
    s = 1/(5*comb(4, x+y))
    d = 1/(9*comb(2, x)*comb(2, y))
    belief = (all_p*s + recent*d) / (s+d)
    qs = np.array([.5, (x+1)/4, all_p, recent, recent if flip else all_p, all_p, belief])
    return np.r_[float(flip), 0., (qs**2*(2-z) + (1-qs)**2*z)/2]


def exhaustive_six(p):
    values = {y: tiny_value(y) for y in product((0, 1), repeat=6)}
    result = {key: np.zeros(len(b.KEYS)) for key in
              ("order", "shared", "permuted", "shared_permuted", "stationary")}
    for y, metric in values.items():
        prob = prod(q if item else 1-q for q, item in zip(p, y))
        same = prod(np.mean(p) if item else 1-np.mean(p) for item in y)
        low = max([q for q, item in zip(p, y) if not item] + [0.])
        high = min([q for q, item in zip(p, y) if item] + [1.])
        shared = max(high-low, 0.)
        shuffled = np.mean([values[perm] for perm in permutations(y)], axis=0)
        result["order"] += prob * metric
        result["shared"] += shared * metric
        result["stationary"] += same * metric
        result["permuted"] += prob * shuffled
        result["shared_permuted"] += shared * shuffled
    return result


class OrderTest(unittest.TestCase):
    def test_all_paths_and_permutations(self):
        p = np.array([0., .16, .68, .47, .47, 1.])
        actual = b.risks([p], n=2)
        for key, expected in exhaustive_six(p).items():
            np.testing.assert_allclose(actual[key][0], expected, rtol=0, atol=1e-13)

    def test_exact_all_totals(self):
        evidence = null_check.check()
        self.assertEqual(evidence["min"], "14/2025")
        self.assertEqual(evidence["max"], "358/46575")
        kernel = b.kernels(8)[1]
        diff = kernel[:, b.KEYS.index("recent")] - kernel[:, b.KEYS.index("all")]
        np.testing.assert_allclose(diff, [float(null_check.symbolic(s)) for s in range(25)],
                                   atol=2e-15, rtol=0)

    def test_symmetric_and_independent(self):
        p = np.random.default_rng(2303).uniform(size=(4, 24))
        ref, switched, reversed_p = b.risks(p), b.risks(1-p), b.risks(p[:, ::-1])
        for name, metric in ref.items():
            np.testing.assert_allclose(metric, switched[name], rtol=0, atol=1e-13)
            if name in {"shared_permuted", "permuted", "stationary"}:
                np.testing.assert_allclose(metric, reversed_p[name], rtol=0, atol=1e-13)

    def test_known_change(self):
        # Prefix flip then same preference is a case where recent should win.
        p = np.array([[0.]*8 + [1.]*16])
        ref = b.risks(p)
        order = b.record(ref["order"][0])
        self.assertEqual(order["flip"], 1.)
        self.assertEqual(order["fisher_alarm"], 1.)
        self.assertAlmostEqual(order["recent"], .01)
        self.assertLess(order["recent_minus_all"], 0)
        self.assertGreater(b.record(ref["permuted"][0])["recent_minus_all"], 0)

    def test_equal_marginals(self):
        ref = b.risks(np.full((1, 24), .5))
        self.assertAlmostEqual(b.record(ref["order"][0])["flip"], 8649/32768)
        self.assertEqual(b.record(ref["shared"][0])["flip"], 0.)
        np.testing.assert_allclose(ref["order"], ref["permuted"], atol=1e-13, rtol=0)

    def test_probability_boundaries(self):
        for value in (np.inf, -1, 1.1, np.nan):
            with self.assertRaises(ValueError):
                b.risks(np.full((1, 24), value))
        with self.assertRaises(ValueError):
            b.risks(np.ones((1, 25)))

    def test_fisher_and_ties(self):
        self.assertEqual(b.fisher_numerator(8, 0, 8), (2, 12870))
        self.assertFalse(b.cell(4, 8, 8)[0])
        self.assertFalse(b.cell(5, 3, 8)[1])
        self.assertTrue(b.cell(5, 3, 8)[0])


def fixture(source, turn, names, scores, prefix=None):
    prompt = prefix or [{"role": "user", "content": source + "?"}]
    return [dict(artifact_id=source, conv_id=source, turn_id=turn, prompt=prompt,
                 assistant_index=i, completion=text, score=value)
            for i, (text, value) in enumerate(zip(names, scores))]


class CandidateTest(unittest.TestCase):
    def test_invalid_kept_in_counts(self):
        bad = fixture("a", "a", ["a", "b"], [1., np.nan])
        repeated = fixture("a", "b", ["a", "b"], [1., 0.])
        repeated[1]["assistant_index"] = 0
        flat = fixture("z", "c", ["a", "b"], [.5, .5])
        valid, active, n = a.project(bad + repeated + flat)
        self.assertEqual((len(valid), len(active), n["invalid"], n["flat"]), (1, 0, 2, 1))

    def test_group_and_ties(self):
        g = a.project(fixture("a", "a", ["a", "b", "c"], [0., 1., 1.]))[1][0]
        self.assertEqual(a.score(g, [0, 1, 1]), (1., 1.))
        self.assertEqual(a.score(g, [0, 0, 0]), (.5, 2/3))
        self.assertEqual(a.score(g, [2, 0, 0]), (0., 0.))

    def test_future_is_not_a_feature(self):
        now = fixture("a", "1", ["one", "two?"], [0., 1.])
        future = now[0]["prompt"] + [{"role": "assistant", "content": "one"},
                                     {"role": "user", "content": "next"}]
        both = now + fixture("a", "2", ["ok", "no"], [0., 1.], future)
        valid, active, _ = a.project(both)
        self.assertEqual(active[0], a.project(now)[1][0])
        outcome = a.continuation(valid, active)
        self.assertEqual(outcome["counts"]["connected"], 1)
        self.assertEqual(outcome["counts"]["chosen_top"], 0)
        future[-1]["content"] = "unrelated"
        after = a.project(both)
        self.assertEqual(a.continuation(*after[:2]), outcome)

    def test_no_held_out_reward_fit(self):
        rows = []
        for i in range(20):
            rows += fixture(str(i), "a", ["a", "b?"], [float(i), -1.])
        active = a.project(rows)[1]
        for flag in [True, False]:
            reference = a.ridge(active, flag)
            held = active[0].fold
            changed = [replace(g, members=tuple(replace(x, score=-x.score) for x in g.members))
                       if g.fold == held else g for g in active]
            alternative = a.ridge(changed, flag)
            for g, expected, actual in zip(active, reference, alternative):
                if g.fold == held:
                    np.testing.assert_array_equal(expected, actual)

    def test_transitive_grouping(self):
        rows = (fixture("1", "a", ["a", "b"], [0., 1.])
                + fixture("2", "b", ["b", "c"], [0., 1.])
                + fixture("3", "c", ["c", "d"], [0., 1.]))
        components = audit.partition(a.project(rows)[1])
        self.assertEqual(len(set(components.values())), 1)


class BoundaryTest(unittest.TestCase):
    def test_forbidden_path(self):
        with self.assertRaisesRegex(ValueError, "outside the repository"):
            sources.safe_cache(sources.ROOT)

    def test_bad_bytes_never_saved(self):
        with patch.object(Path, "exists", return_value=False), \
                patch.object(sources, "urlopen", return_value=io.BytesIO(b"invalid")), \
                patch.object(Path, "mkdir", side_effect=AssertionError("unexpected write")):
            with self.assertRaisesRegex(ValueError, "Invalid SVG training file"):
                sources.svg(sources.DEFAULT_CACHE, fetch=True)

    def test_missing_offline_file_no_download(self):
        with patch.object(Path, "exists", return_value=False), \
                patch.object(sources, "urlopen", side_effect=AssertionError("attempted network")):
            with self.assertRaises(FileNotFoundError):
                sources.svg(sources.DEFAULT_CACHE)


if __name__ == "__main__":
    unittest.main(verbosity=2)
