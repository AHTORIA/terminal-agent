"""Additional R09D, R09R, R09Q, R09H checks. Synthetic arrays only; no encoder load."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from predict import np
import deletion_predict as remove
import deletion_score as ds
import hybrid
from local_support import History, unit
import rerank
import style
import style_score
import audit
import run
from test_r09 import demo, sample_groups
from person_folds import fit


class Deletion(unittest.TestCase):
    def test_matched_size_and_characters(self):
        picked = ds.pairs({0}, [3, 3, 3, 2], [100, 80, 79, 100])
        self.assertEqual(picked["same_size"], [(0, 1), (0, 2)])
        self.assertEqual(picked["same_size_char20"], [(0, 1)])
        self.assertEqual(picked["nearest"], [(0, 1), (0, 2)])
        nearest = ds.pairs({0}, [4, 3, 5, 6], [1] * 4)
        self.assertEqual(nearest["same_size"], [])
        self.assertEqual(nearest["nearest"], [(0, 1), (0, 2)])
        grouped = ds.pairs({0, 3}, [4] * 4, [1] * 4)
        self.assertEqual(grouped["multiple_same_size"], [(0, 1), (0, 2), (3, 1), (3, 2)])
        self.assertEqual(grouped["same_size"], [])

    def test_direction_and_threshold(self):
        sample = ds.one([(0, 1), (0, 2)], [.45, .45, .7], .5)
        self.assertEqual(sample["preference"], .75)
        self.assertEqual(sample["ties"], .5)
        self.assertEqual(sample["correct"], .5)
        self.assertEqual(sample["always_empty"], .5)
        self.assertEqual(sample["reverse"], 0)
        self.assertEqual(ds.one([(0, 1)], [.8, .3], .5)["reverse"], 1.)

    def test_deleting_day_removes_its_lexicon_and_vectors(self):
        text, date, x = demo(17)
        text[0] = "uniqueabracadabra"
        z = x.copy()
        z[:5] = unit(np.arange(x.shape[1], dtype=float))
        h = next(remove.leave_day(text, date, x))
        other = next(remove.leave_day(["different"]*5 + text[5:], date, z))
        self.assertNotIn("uniqueabracadabra", h.lexicon)
        q = unit(np.arange(x.shape[1], dtype=float))
        self.assertEqual(remove.masked(h, q, {"uniqueabracadabra"}),
                         remove.masked(other, q, {"uniqueabracadabra"}))

    def test_rebuild_uses_only_query_offset(self):
        groups, y = sample_groups()
        target = groups.pop(4)
        train = {k: v for g in groups.values() for k, v in g.items()}
        labels = {k: y[k] for k in train}

        def compute():
            raw = fit(train, target, labels)
            record = dict(rows={k: dict(scores=v) for k, v in raw.items()})
            offsets, params, drift = remove.parameters(train, target, labels, record)
            self.assertLess(drift, 1e-9)
            return offsets, params

        offsets, params = compute()
        original = target["40"].numeric
        frozen = {m: np.zeros_like(x) for m, x in original.items()}
        p = remove.apply("40", frozen, offsets, params)
        original["P"] = np.array([33., 22., 11., 44.])
        original["G"] = np.array([-6., 18., 2., 4.])
        off2, par2 = compute()
        self.assertEqual(p, remove.apply("40", frozen, off2, par2))


class Ranking(unittest.TestCase):
    def test_day_influence_is_negative_remaining_score(self):
        text, dates, vectors = demo()
        idx, blocks, docs = rerank.group(text, dates)
        removals = [.41, .57, .33, .64]
        bge = vectors @ vectors[3]
        news = rerank.signals("activity", bge, removals, blocks, docs)
        ce = {i: 0. for i in range(8, 18)}
        rows, days = rerank.competition(idx, news, bge, ce)
        self.assertEqual(days["I"][0], 2)
        self.assertEqual(days["shift"][0], 3)
        self.assertTrue(set(rows["ce_I"]) <= set(ce))
        self.assertEqual(len(rows["ce_I"]), 5)

    def test_hybrid_matches_independent_ranker(self):
        for run_id in (5, 17, 201):
            text, dates, vec = demo(run_id)
            idx, blocks, docs = rerank.group(text, dates)
            dense = (vec @ vec[run_id % len(vec)]).tolist()
            # Include an exact repeated score.
            dense[3] = dense[4]
            values = rerank.signals("work music", dense, np.zeros(len(blocks)), blocks, docs)
            rows, _ = rerank.competition(idx, values, dense, dict(enumerate(dense)))
            self.assertEqual(rows["full_hybrid40"], hybrid.rank("work music", text, dates, dense))
        self.assertEqual(hybrid.standard([4., 4.]), [0., 0.])
        with self.assertRaises(ValueError):
            hybrid.rank("q", ["w"]*5, ["1"]*6, [0.]*5)


class Style(unittest.TestCase):
    def test_no_change_when_negation_absent(self):
        original = "Where are the notes from the notebook?"
        seen, counts, _, _ = style.variants(original)
        self.assertEqual(seen["neg"], original)
        self.assertEqual(counts["neg"], 0)
        seen, counts, first, length = style.variants("Don't they say it wasn’t mentioned in 2010?")
        self.assertEqual((counts["neg"], counts["date"], counts["cue"]), (2, 1, 2))
        self.assertEqual(first, ["don't"])
        self.assertEqual(length, 8)
        self.assertEqual(seen["neg"], "they say it mentioned in 2010?")
        self.assertEqual(seen["all"], "it in ?")

    def test_precision_groups_ties(self):
        labels = {i: {"kind": "abstention" if i < 2 else "test"} for i in range(4)}
        self.assertEqual(style_score.abstention_ap(labels, [0., .5, .5, .5], labels), .75)
        self.assertEqual(style_score.abstention_ap(labels, [.1]*4, labels), .50)
        self.assertEqual(style_score.abstention_ap(labels, [.1]*4, [2, 3]), None)
        decisions = {k: True for k in labels}
        self.assertEqual(style_score.classify(labels, labels, decisions)["balanced_accuracy"], .5)

    def test_length_matching_does_not_cross_person(self):
        labels = {i: {"kind": "abstention" if i < 2 else "test"} for i in range(4)}
        groups = {"X": [0, 2], "Y": [1, 3]}
        meta = {i: (None, ["whether"], size) for i, size in enumerate((3, 7, 5, 4))}
        matches = style_score.aligned(labels, groups, meta, [0., 0., 1., 1.])
        self.assertEqual(matches["first_and_length"]["pairs"], 1)
        self.assertEqual(matches["first"]["pairs"], 2)
        self.assertEqual(matches["length"]["macro"], 1.)


class Audit(unittest.TestCase):
    def test_prior_shift_and_sign_flip(self):
        self.assertEqual(audit.imbalance(1, 0, [.1])[0]["abstention_signal_precision"], None)
        row = audit.imbalance(.8, .6, [.5])[0]
        self.assertAlmostEqual(row["accuracy"], .7)
        self.assertAlmostEqual(row["abstention_signal_precision"], .75)
        self.assertEqual(audit.sign_flip([1., 1., 1.])["p_two_sided"], .25)
        self.assertEqual(audit.sign_flip([1., -1.])["p_two_sided"], 1.)

    def test_no_test_files_read_while_building_commands(self):
        # Strings below are dummy paths. No file accesses are permitted in build().
        base = ["--data", "dummy", "--plan", "x", "--r04", "y", "--encoders", "z"]
        flags = ["--split", "holdout", "--release-holdout", "--test-plan", "sealed-a", "--test-r04", "sealed-b"]
        with patch.object(Path, "open", side_effect=AssertionError("unexpected file read")):
            self.assertEqual(run.build(run.parse(["check"] + base)), [])
            with self.assertRaises(ValueError):
                run.build(run.parse(["check"] + base + flags))
            with self.assertRaises(ValueError):
                run.build(run.parse(["run", "--out", "dest"] + base + flags[:-2]))
            with self.assertRaises(ValueError):
                run.build(run.parse(["run", "--out", "dest", "--split", "holdout"] + base))
            commands = run.build(run.parse(["run", "--out", "dest"] + base + flags))
            self.assertEqual(len(commands), 10)
            self.assertEqual(tuple(Path(cmd[2]).name for cmd in commands[:5]), run.PREDICT)
            self.assertEqual(tuple(Path(cmd[2]).name for cmd in commands[5:]), run.SCORE)
            self.assertTrue(all("--release-holdout" in cmd for cmd in commands))
            self.assertIn("sealed-b", commands[2])
            self.assertNotIn("sealed-b", commands[4])

    def test_source_hash(self):
        self.assertEqual(run.check_code()["sources"], run.source_lock())


if __name__ == "__main__":
    unittest.main()
