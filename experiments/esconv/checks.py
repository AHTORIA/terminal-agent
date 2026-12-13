"""Offline, synthetic checks. Does not open the official data or invoke a model API."""
from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import run
import numpy as np
from sklearn.metrics import f1_score

import evaluation as ev
import prepare
from structural import (Config, K, Sample, Transitions, decide, features, fit_predict, grid, history,
                        keys, load_split, prior, rollout, shuffled)


def toy_train():
    return Sample.make(tuple((-1, a, -1, b, -1, (a+b) % K, 4) for a in range(K) for b in range(K)))


class StrippingTests(unittest.TestCase):
    def test_two_encodings_and_no_text(self):
        orig = {"dialog": [{"speaker": "seeker", "content": "  demo  ", "annotation": {}},
                           {"speaker": "supporter", "annotation": {"strategy": prepare.NAMES[2]},
                            "content": "  abc"}]}
        split = {"dialog": [{"speaker": "usr", "text": "demo"},
                            {"speaker": "sys", "strategy": prepare.NAMES[2], "text": "abc"}]}
        out = prepare.strip(orig, True, b"key")
        self.assertEqual(out, prepare.strip(split, False, b"key"))
        self.assertEqual(prepare.encode([out[0]]), b"[-1,2]" + b"\n")
        self.assertNotEqual(out, prepare.strip(split, False, b"key2"))
        split["dialog"][0]["text"] = "different"
        self.assertNotEqual(out, prepare.strip(split, False, b"key"))
        split["dialog"][1]["strategy"] = "invalid"
        with self.assertRaisesRegex(ValueError, "Unexpected strategy"):
            prepare.strip(split, False, b"key")

    def test_reject_repo_or_tampered_cache(self):
        with self.assertRaises(ValueError):
            prepare.local_path(Path(__file__).parent / "cache")
        with TemporaryDirectory() as scratch:
            (Path(scratch) / "train.jsonl").write_bytes(b"[-1,0]\n")
            with self.assertRaisesRegex(ValueError, "digest"):
                load_split(Path(scratch), "train")


class CausalTests(unittest.TestCase):
    def setUp(self):
        self.train = toy_train()

    def test_indices_and_roles(self):
        s = Sample.make(((4, 3, -1, 5), (-1, -1, 0, 1)))
        np.testing.assert_array_equal(s.group, [0, 0, 1, 1])
        np.testing.assert_array_equal(s.labels, [3, 5, 0, 1])
        self.assertEqual(s.prefixes, ((4,), (4, 3, -1), (-1, -1), (-1, -1, 0)))
        self.assertEqual(history(s.prefixes[1]).prev, (3, 4))
        self.assertEqual([history(x).gap for x in s.prefixes], [0, 1, 2, 0])
        self.assertEqual([history((0,)*n).stage for n in (0, 1, 2, 3, 4, 5, 8, 9, 16, 17)],
                         [0, 1, 2, 3, 3, 4, 4, 5, 5, 6])
        self.assertEqual(list(keys(history(s.prefixes[1]), Config("prefix", 3, 4))),
                         [(2,), (2, 1), (2, 1, 3), (2, 1, 3, 4)])

    def test_future_change_does_not_affect_current_prediction(self):
        a = Sample.make(((-1, 3, -1, 0, 4),))
        b = Sample.make(((-1, 3, -1, 7, -1, 2, 4),))
        self.assertEqual(a.prefixes[:2], b.prefixes[:2])
        for name, c in grid():
            if c.family not in {"extra_trees", "boosted", "logit", "roles_logit"}:
                model = Transitions(self.train, c)
                np.testing.assert_array_equal(model.predict(a.prefixes)[:2], model.predict(b.prefixes)[:2],
                                              err_msg=name)
        self.assertEqual(features(a.prefixes[1], True), features(b.prefixes[1], True))
        self.assertEqual(features((-1, 3, 0, -1), False), features((-1, 2, 7, -1), False))
        self.assertNotEqual(features((-1, 3, 0, -1), True), features((-1, 2, 7, -1), True))

    def test_logits_see_only_prefixes_and_no_test_labels(self):
        a = Sample.make(((-1, 3, -1, 0, 4),))
        no_labels = replace(a, labels=None, group=None)
        for c in (Config("logit", param=.1), Config("roles_logit", param=.1),
                  Config("extra_trees", param=5), Config("boosted", param=7)):
            p = fit_predict(self.train, no_labels, c)["mean"]
            self.assertEqual(p.shape, (3, K))
            np.testing.assert_allclose(p.sum(1), 1.)

    def test_order_shuffling_retains_only_prefix_multisets(self):
        s = Sample.make(((-1, 2, 3, -1, 4, 0, -1, 5, 1),))
        for x, y in zip(s.prefixes, shuffled(s).prefixes):
            self.assertEqual(sorted(x), sorted(y))
            self.assertEqual(tuple(v < 0 for v in x), tuple(v < 0 for v in y))

    def test_rollout_opener_and_consecutive(self):
        config = Config("prefix", 3, 16., 12., tilt=.5)
        roles = ((True, True, False, True), (False, True, True))
        model = Transitions(self.train, config)
        start = int(decide(model.probabilities(()), model.pi, config.tilt))
        p = rollout(self.train, roles, config)
        self.assertEqual(p.shape, (4, K))
        np.testing.assert_allclose(p[0], model.probabilities((start,)))
        np.testing.assert_allclose(p[2], model.probabilities((-1,)))
        np.testing.assert_allclose(p.sum(1), 1.)


class StatisticalTests(unittest.TestCase):
    def test_markov_backoff_and_context_shrinkage(self):
        s = Sample.make(((-1, 0, -1, 2), (-1, 0, 1)))
        model = Transitions(s, Config("markov", depth=3))
        x = model.probabilities((7, 0))
        np.testing.assert_allclose(x, np.array([.5, 1.5, 1.5] + [.5]*5)/6.)
        np.testing.assert_allclose(model.probabilities((7, 7)), prior(s.labels))
        config = Config("prefix", depth=1, alpha=4, beta=12)
        model = Transitions(s, config)
        p = (np.eye(K)[1] + np.eye(K)[2] + 4*model.pi)/6.
        for _ in range(2):
            p = (np.eye(K)[2] + 4*p)/5.
        expected = (12*p + np.eye(K)[0])/13.
        np.testing.assert_allclose(model.probabilities((0, -1)), expected)
        self.assertEqual(np.argmax(model.pi), 0)

    def test_eight_label_metrics_agree_with_sklearn(self):
        s = Sample.make(((-1, 1, 3), (2, -1, 4, 4, 2)))
        y = np.asarray([1, 2, 4, 3, 2])
        x = ev.confusion(s, y)
        self.assertAlmostEqual(ev.macro(x.sum(0)), f1_score(
            s.labels, y, labels=range(8), average="macro", zero_division=0))
        np.testing.assert_allclose(ev.accuracy(x), [.5, 2/3])
        bad = np.full((len(y), K), np.nan)
        with self.assertRaisesRegex(ValueError, "Invalid prediction"):
            ev.outcomes(s, bad, prior(s.labels), Config("majority"))

    def test_whole_conversations_are_resampled_together(self):
        s = Sample.make(((-1, 0), (-1, 1, 1, 1)))
        a = ev.audit_vectors(s, np.array([0, 1, 1, 1]), np.array([1., 0., 0., 0.]))
        b = ev.audit_vectors(s, np.array([1, 0, 0, 0]), np.array([0., 1., 1., 1.]))
        boot = np.array([[2., 0.], [0., 2.]])
        swaps = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
        test = ev.paired(a, b, boot, swaps, "nll_drop")
        self.assertAlmostEqual(test["effect"], .5)
        self.assertAlmostEqual(test["p_two_sided"], 1.)
        np.testing.assert_allclose(test["ci"], [-.95, .95])
        test = ev.paired(a, b, boot, swaps, "macro_f1")
        self.assertAlmostEqual(test["effect"], .25)
        self.assertAlmostEqual(test["p_two_sided"], 3/5)
        np.testing.assert_allclose(test["ci"], [.125]*2)

    def test_holm_and_minimum_effect(self):
        family = [{"p_two_sided": p, "effect": v, "threshold": .01, "ci": [.001, .03]}
                  for p, v in ((.08, .02), (.01, .002), (.012, .01))]
        ev.correct_family(family)
        np.testing.assert_allclose([row["p_holm"] for row in family], [.08, .03, .03])
        self.assertEqual([row["passes"] for row in family], [False, False, True])

    def test_frozen_selection_ties_and_tamper(self):
        rows = [{"name": n, "config": asdict(replace(c, tilt=t)), "accuracy": .1, "macro_f1": .1}
                for n, c in grid() for t in ((0.,) if n in {"repeat", "majority"} else (0., .5, 1.))]
        winners = {}
        for row in rows:
            winners.setdefault(row["name"], row)
        doc = {"code_lf_sha256": run.frozen_files(), "split_sha256": run.DIGESTS,
               "grid": rows, "chosen": winners, "strongest_baseline": "majority"}
        run.validate_selection(doc)
        altered = json.loads(json.dumps(doc))
        altered["chosen"]["prefix"]["config"]["tilt"] = 1.
        with self.assertRaisesRegex(ValueError, "Parameters"):
            run.validate_selection(altered)
        doc["code_lf_sha256"]["run.py"] = "different"
        with self.assertRaisesRegex(ValueError, "protocol changed"):
            run.validate_selection(doc)


if __name__ == "__main__":
    unittest.main(verbosity=2)
