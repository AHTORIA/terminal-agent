"""Offline checks on constructed inputs only. No original documents or reader calls."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from predict import fingerprints, gate, np
from local_support import Feature, History, fusion, ngrams, order, rr, unit
from person_folds import calibrate, fit, outer, solve

spec = importlib.util.spec_from_file_location("r09_scoring", ROOT / "score.py")
scoring = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scoring)


def demo(seed=123):
    rng = np.random.default_rng(seed)
    vectors = unit(rng.normal(size=(20, 9)))
    dates = [str(j // 5) for j in range(20)]
    texts = [f"activity {i} music" if i % 4 == 1 else "work" for i in range(20)]
    return texts, dates, vectors


def sample_groups():
    rg = np.random.default_rng(12345)
    groups = {}
    labels = {}
    for i in range(5):
        block = {}
        for j in range(6):
            key = str(i) + str(j)
            text = f"does {i} do item {j % 3}"
            num = {m: rg.normal(size=(3 if m == "Q" else 4)) for m in ("Q", "T", "G", "C", "P", "M", "csls")}
            block[key] = Feature(unit(rg.normal(size=4)), ngrams(text), num, {"simple": .4}, {})
            labels[key] = int(j % 3 > 0)
        groups[i] = block
    return groups, labels


class TestSupport(unittest.TestCase):
    def test_freeze_and_seal(self):
        self.assertEqual(len(fingerprints()), 4)
        with self.assertRaises(ValueError):
            gate("holdout", False)

    def test_projection_definition(self):
        hist = History(*demo())
        q = unit(np.arange(9.))
        raw = hist.x @ q
        vals = hist.evidence(q, raw)
        for i, x in enumerate(hist.x):
            a, b = q @ hist.u, x @ hist.u
            partial = (raw[i] - a * b) / np.sqrt((1 - a*a) * (1 - b*b))
            self.assertAlmostEqual(partial, vals["P"][i], places=10)
        np.testing.assert_allclose(hist.evidence(hist.u, hist.x @ hist.u)["P"], 0, atol=1e-12)

    def test_duplicating_same_day_is_equal_for_balanced_estimator(self):
        text, date, v = demo()
        h = History(text, date, v)
        means = [v[i].mean(axis=0) for i in h.days]
        j = int(np.argmax(unit(np.stack(means)) @ h.u))
        repeated = np.concatenate([np.tile(ix, 10 if k == j else 1) for k, ix in enumerate(h.days)])
        duplicated = History([text[i] for i in repeated], [date[i] for i in repeated], v[repeated])
        np.testing.assert_allclose(duplicated.u, h.u, atol=1e-12)
        resampled = unit(v[repeated].mean(axis=0))
        np.testing.assert_allclose(resampled, h.repeated_u, atol=1e-12)
        self.assertFalse(np.allclose(h.u, h.repeated_u))

    def test_high_frequency_excludes_entire_date(self):
        h = History(*demo())
        for day in h.days:
            other = np.delete(h.x, day, axis=0)
            for j in day:
                self.assertAlmostEqual(h.density[j], np.sort(other @ h.x[j])[-10:].mean())

    def test_fusion_ties(self):
        scores = dict.fromkeys(range(6), .34)
        self.assertEqual(order(scores), [5, 4, 3, 2, 1])
        self.assertEqual(order(scores, prefer_recent=False), [0, 1, 2, 3, 4])
        self.assertEqual(fusion(scores, list(scores.values())), [5, 4, 3, 2, 1])
        self.assertAlmostEqual(rr(scores)[0], np.mean(1 / np.arange(61, 67)))

    def test_input_checks_and_no_cache_drift(self):
        h = History(*demo())
        q = unit(np.arange(9.))
        vec = {name: h.x @ q for name in ["bge", "rrf", "bm25"]}
        ce = dict(enumerate(vec["bge"]))
        f, d = h.features("music football", q, vec, ce, 0.)
        self.assertAlmostEqual(f.confidence["coverage"], .5)
        self.assertLess(d, 1e-9)
        self.assertEqual(len(set(f.ranking["ce+P"])), 5)
        vec["bge"] = vec["bge"] + .001
        with self.assertRaises(ValueError):
            h.features("music football", q, vec, ce, 0.)


class TestFit(unittest.TestCase):
    def test_against_primal(self):
        from scipy.special import expit
        from scipy.optimize import minimize
        rng = np.random.default_rng(1729)
        # Include a badly imbalanced, low-rank case where the intercept changes.
        for d in (1, 3, 9, 50):
            n = 215
            x = rng.normal(size=(n, d)) / np.sqrt(d)
            y = (.2*x[:, 0] + rng.normal(size=n) > -1).astype(float)
            a, intercept = solve(x @ x.T, y)

            def primal(w):
                logits = x @ w[:-1] + w[-1]
                r = expit(logits) - y
                loss = np.logaddexp(0., logits).sum() - y @ logits + .5 * w[:-1] @ w[:-1]
                return loss, np.r_[x.T @ r + w[:-1], r.sum()]

            alt = minimize(primal, np.zeros(d+1), jac=True, method="BFGS", options={"gtol": 1e-9})
            self.assertLess(np.max(abs(alt.jac)), 1e-5)
            ours = np.r_[x.T @ a, intercept]
            self.assertLess(np.max(abs(primal(ours)[1])), 1e-6)
            np.testing.assert_allclose(ours, alt.x, atol=1e-5)

    def test_invalid_split(self):
        with self.assertRaises(ValueError):
            solve(np.eye(3), np.ones(3))
        groups, y = sample_groups()
        train = groups[0]
        with self.assertRaises(ValueError):
            fit(train, groups[1], y)
        with self.assertRaises(ValueError):
            fit(train, train, {k: y[k] for k in train})
        with self.assertRaises(ValueError):
            outer(groups, y, {0: train})

    def test_target_peers_and_row_order_cannot_change_prediction(self):
        groups, y = sample_groups()
        target = groups.pop(4)
        train = {k: v for g in groups.values() for k, v in g.items()}
        labels = {k: y[k] for k in train}
        alone = fit(train, {"40": target["40"]}, labels)
        together = fit(dict(reversed(list(train.items()))), target, labels)
        for name in alone["40"]:
            self.assertAlmostEqual(alone["40"][name], together["40"][name], places=12)
        thresholds, estimates = outer(groups, labels, {4: target})
        self.assertEqual(estimates.keys(), target.keys())
        for m, val in thresholds.items():
            self.assertTrue(np.isfinite(val))
            self.assertAlmostEqual(estimates["40"][m], together["40"][m], places=12)

    def test_quantile_excludes_negatives_and_ties_pass(self):
        pred = {j: {"a": j // 2} for j in range(22)}
        labels = {j: int(0 < j <= 20) for j in range(22)}
        value = calibrate(pred, labels)["a"]
        self.assertEqual(value, 1)
        self.assertEqual(sum(pred[j]["a"] < value for j in range(1, 21)), 1)

    def test_paired_resampling_is_person_weighted_for_auc(self):
        a = [dict(within_auc=(.8, 1), recall_at_5=(1, 1)), dict(within_auc=(.2, 1), recall_at_5=(1, 3))]
        b = [dict(within_auc=(.5, 1), recall_at_5=(0, 1)), dict(within_auc=(.5, 1), recall_at_5=(2, 3))]
        result = scoring.contrast(a, b, np.array([[0, 0], [0, 1], [1, 1]]))
        self.assertEqual(result["within_auc"]["difference"], 0)
        self.assertEqual(result["recall_at_5"]["difference"], 0)
        self.assertEqual(result["within_auc"]["person_deltas"], [.3, -.3])


if __name__ == "__main__":
    unittest.main()
