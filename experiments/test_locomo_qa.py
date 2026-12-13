"""Unit fixtures for protocol and refusal-to-score behavior. No model or public data."""
import json
import hashlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import locomo_reader as reader
from locomo_qa_score import adjust, compare


def fake_record(prompt):
    payload = json.dumps([{"role": "user", "content": prompt}], separators=(",", ":"), ensure_ascii=False)
    return dict(id=reader.digest(prompt), value="", call=dict(http=200, input=20, output=3,
                prompt_digest=hashlib.sha256(payload.encode()).hexdigest()))


class QA(unittest.TestCase):
    def test_display_order_guard(self):
        h = SimpleNamespace(texts=("first", "second"), times=("yesterday", "today"))
        t = {"QA_PROMPT": "plain {}", "QA_PROMPT_CAT_5": "choice {}"}
        self.assertEqual(reader.render(h, "q", [1, 0], t, False),
                         "today: second\nyesterday: first\n\nplain q")
        self.assertEqual(reader.render(h, "x", [], t, True), "\n\nchoice x")
        for ids in ([0, 0], [2], [-1], [False], list(range(6))):
            with self.assertRaises(ValueError):
                reader.render(h, "x", ids, t, False)

    def test_default_is_flagged(self):
        opts = ("red", "blue")
        self.assertEqual(reader.decode(" (A)\n", opts), ("red", False))
        self.assertEqual(reader.decode("b", opts), ("blue", False))
        self.assertEqual(reader.decode("?", opts), ("blue", True))
        self.assertEqual(reader.decode("123", opts), ("blue", True))
        self.assertEqual(reader.decode("word", opts), ("word", False))
        self.assertEqual(reader.decode("word", ()), ("word", False))

    def test_forged_checkpoint(self):
        p = "示例"
        r = fake_record(p)
        tasks = [(r["id"], p)]
        reader.check_part([r], tasks)
        with self.assertRaises(ValueError):
            reader.check_part([], tasks)
        for k, v in (("http", 502), ("prompt_digest", "changed"), ("output", 33)):
            with self.assertRaises(ValueError):
                reader.check_part([dict(r, call=dict(r["call"], **{k: v}))], tasks)

    def test_no_guessing_when_fields_missing(self):
        with self.assertRaises(ValueError):
            reader.question("x", False, ("", "none"))
        self.assertNotIn("DATE", reader.question("x", False, ()))
        self.assertIn("DATE", reader.question("x", True, ()))
        self.assertIn("(a) red (b) blue", reader.question("x", False, ("red", "blue")))

    def test_prohibited_labels_cannot_enter_prompts(self):
        h = SimpleNamespace(texts=("red", "blue"), times=("today", "tomorrow"))
        targets = [SimpleNamespace(key="Q", kind="1", block="X", response="private-key")]
        stub = [(h, [SimpleNamespace(text="Where?")], targets)]
        with patch("locomo_reader.groups", return_value=stub):
            t = {"QA_PROMPT": "plain {}"}
            self.assertEqual(list(reader.frames(None, ["none"], t, None))[0][1], "\n\nplain Where?")
        with self.assertRaises(ValueError):
            list(reader.frames(None, ["none", "none"], {}, None))

    def test_signs_and_multiplicity(self):
        self.assertEqual(adjust({"a": .02, "b": .03}), {"a": .04, "b": .04})
        a = {"q": dict(f1=0, recall=1, included=True, block="a")}
        b = {"q": dict(f1=1, recall=0, included=True, block="a")}
        self.assertEqual(compare(a, b, ["q"])["changes"], {"evidence_up_answer_down": 1})


if __name__ == "__main__":
    unittest.main()
