"""Offline checks with invented text only. Run with unittest discover on this directory."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pm_data as pm
import pm2_data
import pm2_labels
import quiz
import score


class Boundaries(unittest.TestCase):
    def test_cutoff_excludes_future_and_roles(self):
        messages = [{"role": "assistant", "content": "about the user"},
                    {"role": "user", "content": "first"},
                    {"role": "system", "content": "control"},
                    {"role": "user", "content": "first"},
                    {"role": "user", "content": "future"}]
        self.assertEqual(pm.visible(messages, 4), [(1, "first"), (3, "first")])
        self.assertRaises(ValueError, pm.visible, messages, 6)
        item = pm.PublicInput("sample", "thread", 4, "today?", "(a) red (b) blue (c) yellow (d) green")
        messages_seen = quiz.prompt(item, messages, "bm25", {"sample": {"bm25": [1, 3]}})
        text = json.dumps(messages_seen)
        self.assertNotIn("future", text)
        self.assertNotIn("about the user", text)
        self.assertNotIn("sample", text)
        self.assertEqual(text.count("first"), 2)
        self.assertRaises(ValueError, quiz.prompt, item, messages, "bm25", {"sample": {"bm25": [4]}})

    def test_rank_clip(self):
        text = "a" * 600 + "b" * 30 + "c" * 299
        self.assertEqual(pm.clip(text), "a" * 600 + "…" + "c" * 299)
        self.assertEqual(pm.plan_for([1.0] * 7, list(enumerate("abcdefg"))), [2, 3, 4, 5, 6])
        self.assertEqual(pm.plan_for([6, 0, 3, 4, 5, 1, 2], list(enumerate("abcdefg"))), [0, 2, 3, 4, 6])

    def test_decode(self):
        self.assertEqual(quiz.normalize("Maybe (a), maybe (c). <final_answer> (D)"), "d")
        self.assertEqual(quiz.normalize("(B)"), "b")
        self.assertIsNone(quiz.normalize("(a) or (d)"))
        self.assertIsNone(quiz.normalize("uncertain"))
        self.assertEqual(quiz.normalize("b</final_answer>"), "b")

    def test_prefix_resume(self):
        cfg = {"condition": "dry"}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "log"
            p.write_text(json.dumps({"config": cfg}) + "\n" + json.dumps({"id":"q", "method":"bge"}) + "\n",
                         encoding="utf8")
            self.assertEqual(quiz.resume_state(p, cfg, [("q", "bge")], True), 1)
            self.assertRaises(ValueError, quiz.resume_state, p, cfg, [("q", "none")], True)
            self.assertRaises(ValueError, quiz.resume_state, p, cfg, [("q", "bge")], False)

    def test_score_denominator_and_pairing(self):
        labels = {"1": pm.Annotation("alice", "A", "d"), "2": pm.Annotation("alice", "A", "b"),
                  "3": pm.Annotation("bob", "B", "b")}
        pred = {"1": {"u":"d","v":"d"}, "2": {"u":"b","v":None}, "3":{"u":None,"v":"b"}}
        with patch.object(score, "RESAMPLES", 100):
            scores = score.score(list(labels), labels, pred, ["u","v"], [("u","v")])
        self.assertEqual(scores["condition_scores"]["u"]["correct"][:2], [2,3])
        self.assertEqual(scores["condition_scores"]["u"]["persona_macro_percent"], 50.0)
        self.assertEqual(scores["condition_scores"]["v"]["persona_macro_percent"], 75.0)
        self.assertEqual(scores["paired_differences"]["u-minus-v"]["persona_groups"], 2)
        self.assertEqual(scores["paired_differences"]["u-minus-v"]["difference_pp"], 0.0)
        self.assertRaises(ValueError, score.score, ["1","2"], labels, pred, ["u","v"], [])

    def test_held_out_guard_before_filesystem(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertRaisesRegex(ValueError, "sealed", pm2_data.membership, root, "holdout")
            self.assertRaisesRegex(ValueError, "Explicit release", pm2_data.download_data, root, "holdout")
            self.assertFalse(list(root.iterdir()))

    def test_unique_source_and_ambiguous(self):
        h = ("one", "two", "one", "two", "last")
        self.assertEqual(pm2_labels.locate(h, ("one", "two")), ((0,1),(2,3)))
        self.assertEqual(pm2_labels.locate(h, ("nothing",)), ())
        info = pm2_labels.Alignment("X", "withdraw", "ask_to_forget", "self", True,
                                    pm2_labels.locate(h, ("two","last")))
        self.assertEqual(info.withdrawal, 4)
        amb = pm2_labels.Alignment("X", "withdraw", "ask_to_forget", "self", True,
                                   pm2_labels.locate(h, ("one","two")))
        self.assertIsNone(amb.withdrawal)
        self.assertEqual(amb.span, ())

    def test_transport_simulated_handler(self):
        # No httpx dependency or external socket needed.
        class MockResponse:
            @staticmethod
            def raise_for_status():
                pass

            @staticmethod
            def json():
                return {"choices": [{"message": {"content": "<final_answer> (c)"}}]}

        class MockClient:
            def post(self, endpoint, **opts):
                meter.rows.append({"http": 200, "schema": "text", "input": 41, "output": 7})
                return MockResponse()

        meter = quiz.RequestMeter()
        row = quiz.make_prediction(MockClient(), "local-test", "unused", meter, quiz.request([], "choice"))
        self.assertEqual(row["pred"], "c")
        self.assertEqual(row["request"]["input"], 41)
        self.assertNotIn("unused", json.dumps(row))
        self.assertNotIn("final_answer", json.dumps(row))


if __name__ == "__main__":
    unittest.main()
