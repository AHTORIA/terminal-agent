"""Tiny synthetic contract tests. No upstream files, models or connection needed."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from esm_data import download, evidence_indices, iter_public, project, read_cache, write_once
from esm_score import auc, evaluate


def fixture():
    return {
        "id": "p2",
        "event_experience": [{"conv_id": "p2_conv_1"}, {"conv_id": "p2_conv_2"}],
        "dialog_history": [
            {"id": "p2_conv_1", "timestamp": "2026-10-03", "dialogue": [
                {"idx": 1, "role": "supporter", "content": "never use"},
                {"idx": 2, "role": "seeker", "content": "sunrise"}]},
            {"id": "esc1"},  # Deliberately missing content. No seed access is permitted.
            {"id": "p2_conv_2", "timestamp": "2026-09-27", "dialogue": [
                {"idx": 1, "role": "seeker", "content": "moon"}]},
        ],
        "questions": [
            {"id": "esc1"}, {"id": "timeline"},
            {"id": "p2_conv_1", "questions": [
                {"question": "What came next?", "capability": "temporal reasoning",
                 "evidence": ["p2_conv_1:2", "p2_conv_1:1", "esc1:5", "p2_conv_1:2", "p2_event_1"]},
                {"question": "What about a comet?", "capability": "abstention", "evidence": []},
            ]},
        ],
    }


class SourceTest(unittest.TestCase):
    def test_no_seed_supporter_or_future_metadata(self):
        public, tags, n = project(fixture())
        self.assertEqual(n, 2)
        self.assertEqual(public["history"], ["moon", "sunrise"])
        self.assertEqual(public["dates"], ["2026-09-27", "2026-10-03"])
        self.assertEqual(set(public), {"history", "dates", "queries"})
        self.assertEqual(list(public["queries"].values()), ["What came next?", "What about a comet?"])
        self.assertEqual(tags.keys(), public["queries"].keys())
        first = next(iter(tags.values()))
        self.assertEqual(first["indices"], [1])
        self.assertEqual(first["raw_count"], 5)
        self.assertEqual(first["unique_count"], 4)
        self.assertEqual(first["invalid"], {"seed": 1, "event": 1, "supporter": 1})

    def test_no_fuzzy_or_foreign_reference_repair(self):
        row = evidence_indices(["p2_conv_1;1", "p3_conv_1:1", "p2_conv_1:9"], {"p2_conv_1:1": 0}, {})
        self.assertEqual(row["indices"], [])
        self.assertEqual(row["invalid"], {"unrecognized": 1, "unresolved_turn": 2})

    def test_closed_before_network_or_disk(self):
        with patch("urllib.request.urlopen", side_effect=AssertionError("network used")):
            with self.assertRaises(ValueError):
                download(Path("missing"), "holdout")
            with self.assertRaises(ValueError):
                next(iter_public(Path("missing"), "holdout"))
            with self.assertRaises(ValueError):
                read_cache(Path("missing"), "holdout", "annotations")

    def test_reject_duplicate_instead_of_collapsing(self):
        p = fixture()
        turn = p["dialog_history"][0]["dialogue"][0]
        p["dialog_history"][0]["dialogue"].append(turn)
        with self.assertRaises(ValueError):
            project(p)

    def test_resume_does_not_overwrite(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "cache.json"
            self.assertEqual(write_once(path, {"a": 1}), write_once(path, {"a": 1}))
            with self.assertRaises(ValueError):
                write_once(path, {"a": 0})
            self.assertEqual(path.read_bytes(), b'{"a":1}\n')


class MetricsTest(unittest.TestCase):
    def setUp(self):
        _, self.tags, _ = project(fixture())
        self.yes, self.no = self.tags
        self.sizes = {self.yes: 2, self.no: 2}

    def test_ordinary_and_ambiguous_scores(self):
        pred = {self.yes: [1], self.no: []}
        report = evaluate(self.tags, pred, self.sizes)
        self.assertEqual(report["all_positive"]["recall_at_5"], 0.25)
        self.assertEqual(report["fully_visible_positive"]["n"], 0)
        self.assertIsNone(report["fully_visible_positive"]["recall_at_5"])
        self.assertEqual(report["returned_on_abstention"]["rate"], 0)
        self.assertEqual(report["all_positive"]["visible_only_recall_at_5"], 1)
        self.tags[self.no].update(raw_count=1, unique_count=1, indices=[1])
        pred[self.no] = [1]
        self.assertEqual(evaluate(self.tags, pred, self.sizes)["returned_on_abstention"]["rate"], 1)

    def test_invalid_prediction(self):
        for items in [[-1], [2], [True], [1, 1]]:
            with self.assertRaises(ValueError):
                evaluate(self.tags, {self.yes: items, self.no: []}, self.sizes)
        with self.assertRaises(ValueError):
            evaluate(self.tags, {self.yes: [1]}, self.sizes)

    def test_auc_ties_and_direction(self):
        for value in (0, 0.5, 1):
            self.assertEqual(auc(self.tags, {self.yes: value, self.no: 0.5}, self.tags), value)


if __name__ == "__main__":
    unittest.main()
