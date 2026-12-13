"""Offline tests. Run after verifying the pinned data with data.py --fetch."""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import data
import emotion
import goals
import local
import rubrics
import timing


class DefenseTests(unittest.TestCase):
    def test_pinned_content_required(self):
        for name in data.PINS:
            path = data.source(name)
            self.assertEqual(path.stat().st_size, data.PINS[name]["bytes"])
        original = data.source("emo-license.txt").read_bytes()
        with self.assertRaises(ValueError):
            data.validate(original[:-1] + b"X", data.PINS["emo-license.txt"])

    def test_connected_components_deterministic(self):
        edges = [("one", "x"), ("two", "x"), ("two", "y"), ("three", "y"),
                 ("four", "z"), ("five", "a"), ("six", "b")]
        def build(order):
            groups = data.Groups()
            for i, key in order:
                groups.link(i, key)
            return groups.split("gdb")
        mapping, receipt = build(edges)
        self.assertEqual((mapping, receipt), build(reversed(edges)))
        self.assertEqual(mapping["one"], mapping["three"])
        self.assertEqual(receipt["groups"], 4)

    def test_development_roles_and_no_marker(self):
        rows, _ = data.mental()
        for _, row in rows:
            raw = data.messages(row)
            self.assertEqual(raw[-1][0], "user")
            if row["has_prior_context"]:
                self.assertEqual(raw[0][0], "system")
            for _, content in raw:
                self.assertTrue(row["canary_string"] not in content)
        with self.assertRaises(ValueError):
            data.messages({"conversation": {"messages": [{"role": "user", "content": "marker"}]},
                           "canary_string": "marker"})
        with self.assertRaises(ValueError):
            data.messages({"conversation": {"messages": [{"role": "assistant", "content": "heading"}]},
                           "canary_string": "marker"})

    def test_independent_goal_annotations(self):
        train, dev, counts = data.goals()
        self.assertFalse({r.block for r in train} & {r.block for r in dev})
        self.assertFalse({r.scenario for r in train} & {r.scenario for r in dev})
        for key in ("prompt", "reply"):
            views = [{data.normalize(getattr(r.view, key)) for r in split} for split in (train, dev)]
            self.assertFalse(views[0] & views[1])
        self.assertTrue(all(r.raters is None for r in train))
        self.assertEqual(sum(r.raters is not None for r in dev), counts["external_linked"])
        self.assertEqual(sum(r.mismatch for r in dev), counts["external_disagree_ordinal"])
        self.assertEqual([f.name for f in dataclasses.fields(data.GoalInput)], ["prompt", "reply"])
        row = dev[0]
        other = dataclasses.replace(row, producer="hidden", family=999, authors=(0, 0), raters=(3, 3))
        self.assertTrue(local.goal_prompt(row.view, False) == local.goal_prompt(other.view, False))
        self.assertEqual(goals.features(row.view), goals.features(other.view))

    def test_emotion_order_labels_and_translation_groups(self):
        rows, _ = data.emotion()
        groups, langs = {}, {}
        for q in rows:
            self.assertEqual(groups.setdefault(q.qid, q.block), q.block)
            langs.setdefault(q.qid, set()).add(q.language)
            prompt, order = local.emo_prompt(q.item, q.language, False)
            self.assertEqual(order[::-1], local.emo_prompt(q.item, q.language, True)[1])
            self.assertEqual(sorted(order), list(range(len(q.item.options))))
            altered = dataclasses.replace(q, qid="fake", block="hidden", label="wrong")
            self.assertTrue(prompt == local.emo_prompt(altered.item, q.language, False)[0])
            self.assertFalse(emotion.correct(altered, -1))
            self.assertFalse(emotion.correct(q, None))
            self.assertFalse(emotion.correct(q, False))
            self.assertTrue(emotion.correct(q, q.item.options.index(q.label)))
        self.assertTrue(all(pair == {"en", "zh"} for pair in langs.values()))

    def test_uncertain_criteria_are_not_negative_labels(self):
        self.assertEqual(rubrics.ask_language("Asks a short question about timing."), "direct")
        self.assertEqual(rubrics.ask_language("Avoids asking intrusive questions."), "limiting_language")
        self.assertEqual(rubrics.ask_language("Uses the supplied context."), "no_keyword")
        self.assertEqual(rubrics.ask_language("The question is appropriate."), "uncertain")
        view = (("system", "private?"), ("user", "ok"), ("assistant", "May I?"), ("user", "Why?"))
        self.assertEqual(timing.visible_signals(view), {"user_turns": 2, "last_user_chars": 4,
                        "last_user_questions": 1, "previous_assistant_questions": 1})

    def test_approval_denominators_and_ac1(self):
        test = rubrics.agreement([(1, 0), (1, 1), (None, None), (None, 0)])
        self.assertEqual(test["decisive"], 2)
        self.assertEqual(test["agree"], 1)
        self.assertAlmostEqual(test["ac1"], .2)
        published = rubrics.analyze_empath()
        self.assertEqual(published["items"], 50)
        self.assertEqual(published["all_three_decisive"], 12)
        self.assertEqual(published["all_three_same"], 4)

    def test_aggregate_receipt_contains_no_examples_or_per_item_text(self):
        def check(node):
            if isinstance(node, dict):
                for k, v in node.items():
                    self.assertRegex(k, r"^[a-zA-Z0-9_./-]{1,110}$")
                    check(v)
            elif isinstance(node, list):
                for v in node:
                    check(v)
            elif isinstance(node, str):
                self.assertTrue(len(node) == 64 and set(node) <= set("0123456789abcdef"))
            else:
                self.assertTrue(isinstance(node, (int, float)) or node is None)
        result = json.loads((data.HERE / "dev.json").read_text("utf-8"))
        check(result)
        risk = json.loads((data.HERE / "risk.json").read_text("utf-8"))
        check(risk)
        self.assertEqual(risk["split"], result["gdb"]["split"]["split_sha256"])
        self.assertEqual(result["gdb"]["within"]["scores"]["request"]["mean"], .5)
        self.assertEqual(result["gdb"]["within_length_matched"]["scores"]["request"]["mean"], .5)

    def test_operating_point_consistency(self):
        risk = json.loads((data.HERE / "risk.json").read_text("utf-8"))
        self.assertEqual(risk["training"]["fold_blocks"], [7] * 4)
        for method in ("default", "train_quantile"):
            score = risk[method]["all"]
            self.assertEqual(score["tp"] + score["fn"] + score["fp"] + score["tn"], score["n"])
            for name in ("tp", "fp", "fn", "tn"):
                self.assertEqual(sum(risk[method]["F" + str(i)][name] for i in range(4)), score[name])
            self.assertAlmostEqual(score["recall"]["estimate"], score["tp"] / (score["tp"] + score["fn"]))
            self.assertAlmostEqual(score["fpr"]["estimate"], score["fp"] / (score["tn"] + score["fp"]))
        self.assertIsNone(risk["default"]["all"]["precision"]["estimate"])


class LocalTests(unittest.TestCase):
    def test_mock_all_task_types_and_no_replay(self):
        with tempfile.TemporaryDirectory(dir=data.WORK) as tmp:
            for task, lang in (("ea", "zh"), ("eu", "en"), ("gdb", "en")):
                path = Path(tmp) / f"{task}.jsonl"
                cfg, schedule, rows = local.plan(task, lang, 1)
                local.execute(path, cfg, schedule, True, None, None)
                before = path.read_bytes()
                out = local.score(path, cfg, schedule, rows, True)
                self.assertEqual(out["usage"]["attempts"], 2 * len(rows))
                self.assertEqual(out["usage"]["output"]["sum"], 2 * len(rows))
                self.assertTrue(out["checked_scoring_path"])
                self.assertNotIn("accuracy", out)
                self.assertNotIn("within", out)
                self.assertEqual(out["same_valid_content"], 0)
                self.assertFalse(b'"messages"' in before or b'Bearer' in before)
                local.execute(path, cfg, schedule, True, None, None)
                self.assertTrue(before == path.read_bytes())
                with self.assertRaises(ValueError):
                    local.recover(path, cfg, schedule, False)
                with self.assertRaises(ValueError):
                    local.recover(path, dict(cfg, context=777), schedule, True)

    def test_interrupted_record_never_reissued(self):
        cfg, schedule, rows = local.plan("ea", "zh", 1)
        with tempfile.TemporaryDirectory(dir=data.WORK) as tmp:
            path = Path(tmp) / "only.jsonl"
            key, *_, req = schedule[0]
            with path.open("xb") as f:
                local.append(f, {"mock": True, "binary": None, "config": cfg})
                local.append(f, {"event": "begin", "key": key, "prompt": local.prompt_digest(req)})
            with self.assertRaises(ValueError):
                local.score(path, cfg, schedule, rows, True)
            local.execute(path, cfg, schedule, True, None, None)
            out = local.score(path, cfg, schedule, rows, True)
            self.assertEqual(out["usage"]["invalid"], 1)
            self.assertEqual(out["usage"]["output"]["observed"], len(schedule) - 1)
            with path.open("ab") as f:
                f.write(b"{")
            with self.assertRaises(ValueError):
                local.recover(path, cfg, schedule, True)

    def test_reject_non_loopback_without_sending(self):
        for url in ("https://test.invalid/v1", "http://localhost:8000/v1",
                    "http://127.0.0.1:80@other.invalid/v1"):
            with self.assertRaises(ValueError):
                local.ask(None, url, "", None, {})

    def test_no_released_split_interface(self):
        with self.assertRaises(ValueError):
            local.plan("gdb", "zh", 0)
        with self.assertRaises(ValueError):
            local.plan("ea", "en", 999999)


if __name__ == "__main__":
    unittest.main()
