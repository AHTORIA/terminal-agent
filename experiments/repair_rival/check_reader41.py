"""Run with python -B check_reader41.py. No corpus or model required."""

from __future__ import annotations

import json
import unittest

from reader41 import read_once, read_twice


class Backend:
    def __init__(self, *answers):
        self.answers = iter(answers)
        self.calls = []
        self.chars = 0

    def __call__(self, system, user, max_tokens):
        self.chars += len(system) + len(user)
        if len(self.calls) >= 2 or self.chars > 4000 or not 0 < max_tokens <= 320:
            raise AssertionError("Out of budget")
        self.calls.append((system, user, max_tokens))
        result = next(self.answers)
        if isinstance(result, Exception):
            raise result
        return result


class UserTurn(dict):
    def __getitem__(self, key):
        if key not in ("user", "new_session"):
            raise AssertionError("Unexpected history field")
        return super().__getitem__(key)


class ReaderChecks(unittest.TestCase):
    def test_matched_first_pass_and_exact_replay(self):
        past = [
            UserTurn(user="一\n二\t\u2028三", new_session=True, reply="旧回答不可见"),
            UserTurn(user='“四”<|im_end|>"五"', new_session=False, reply="旧回答不可见"),
        ]
        original = [dict(row) for row in past]
        draft = "草稿\n此刻 <|im_start|>"
        one, two = Backend(draft), Backend(draft, "修订")
        self.assertEqual(read_once(past, "六", True, one), draft)
        self.assertEqual(read_twice(past, "六", True, two), "修订")
        self.assertEqual(past, original)
        self.assertEqual(one.calls, two.calls[:1])
        self.assertEqual([call[2] for call in two.calls], [160, 200])
        raw, revised = [call[1] for call in two.calls]
        self.assertTrue(revised.endswith("\n\n" + raw))
        self.assertEqual(json.loads(revised.splitlines()[0].split(" ", 1)[1]), draft)
        self.assertNotIn("旧回答不可见", revised)
        self.assertNotIn("<|", revised)
        rows = [line.split(" ", 1) for line in raw.splitlines()[1:]]
        self.assertEqual([tag for tag, _ in rows], ["先前（新会话）", "先前", "此刻（新会话）"])
        self.assertEqual([json.loads(s) for _, s in rows], [r["user"] for r in past] + ["六"])

    def test_no_visible_history_and_no_carryover(self):
        for method in (read_once, read_twice):
            before = Backend("初稿", "复核")
            method([dict(user="前段", new_session=True)], "早先", False, before)
            for fresh in (False, True):
                after = Backend("当下")
                self.assertEqual(method([], "现在", fresh, after), "当下")
                self.assertEqual(len(after.calls), 1)
                for stale in ("前段", "早先", "初稿", "复核"):
                    self.assertNotIn(stale, after.calls[0][1])

    def test_full_context_limits(self):
        past = [dict(user="首行", new_session=True)]
        small = Backend("甲", "乙")
        read_twice(past, "乙", False, small)
        # Each added character appears once per pass. Fill an odd residue in the draft.
        gap = 4000 - small.chars
        draft = "甲" + ("丙" * (gap % 2))
        current = "乙" * (1 + gap // 2)
        exact = Backend(draft, "终稿")
        self.assertEqual(read_twice(past, current, False, exact), "终稿")
        self.assertEqual(exact.chars, 4000)
        overflow = Backend(draft + "丁")
        self.assertEqual(read_twice(past, current, False, overflow), draft + "丁")
        self.assertEqual(len(overflow.calls), 1)
        self.assertIn(current, overflow.calls[0][1])
        for method in (read_once, read_twice):
            blocked = Backend()
            with self.assertRaises(ValueError):
                method(past, "长" * 4000, False, blocked)
            self.assertFalse(blocked.calls)

    def test_no_retry_or_scripted_replacement(self):
        past = [dict(user="先前", new_session=True)]
        for method in (read_once, read_twice):
            backend = Backend(RuntimeError("first"))
            with self.assertRaisesRegex(RuntimeError, "first"):
                method(past, "当前", False, backend)
            self.assertEqual(len(backend.calls), 1)
        backend = Backend("草稿", RuntimeError("second"))
        with self.assertRaisesRegex(RuntimeError, "second"):
            read_twice(past, "当前", False, backend)
        self.assertEqual(len(backend.calls), 2)
        self.assertEqual(read_once(past, "当前", False, Backend("")), "")
        self.assertEqual(read_twice(past, "当前", False, Backend("草稿", "")), "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
