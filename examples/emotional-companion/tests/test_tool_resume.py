"""A failed response may already have committed one or more SQLite mock tools."""
import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path

from core.graph import PlannerContext, build_graph
from core.grounding import SAFE_REPLY
from core.schema import TurnInput
from main import run_turn
from test_critic_routes import ScriptedModel, structured

PLAN = structured("ResponsePlan", {"intent": "陪伴", "tone": "温和", "steps": ["回应"]})
MEMORY = structured("MemoryProposal", {"facts": [], "lookup_terms": []})
MUSIC = structured("play_music", {"mood": "紧张"})
REMINDER = structured("set_reminder", {"time": "08:00", "task": "带卡"})
SUPPORT = structured("SupportLine", {"empathy": "我在，陪你听一会儿。"})
REVIEW = structured("DraftAssessment", {"base_score": 94, "comments": "通过", "max_characters": None})


class ToolResumeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "example.db"
        self.turn = TurnInput(user_id="a", turn_id="same", user_input="有点紧张，放首歌吧。")
        self.graph = build_graph()

    def attempt(self, turn, *replies):
        def responses():
            yield from replies
            raise TimeoutError("fixture: next provider call unavailable")

        self.model = ScriptedModel(messages=responses())
        with redirect_stdout(io.StringIO()):
            return run_turn(self.graph, PlannerContext(self.model, self.db), turn, False)

    def rows(self):
        with closing(sqlite3.connect(self.db)) as db:
            return db.execute("SELECT user_id,turn_id,name,receipt FROM companion_tools ORDER BY 1,2,3").fetchall()

    def test_retry_needs_neither_a_second_tool_choice_nor_another_memory_write(self):
        with self.assertRaises(TimeoutError):
            self.attempt(self.turn, PLAN, MEMORY, MUSIC)
        before = self.rows()
        self.assertEqual(len(before), 1)
        reply = self.attempt(self.turn, PLAN, SUPPORT, REVIEW)
        self.assertIn("已为你模拟播放", reply)
        self.assertEqual(self.rows(), before)
        self.assertEqual([r["name"] for r in self.model.requests[1]["completed"]], ["play_music"])
        self.assertEqual(len(self.model.requests), 3)

    def test_resume_partial_request_in_order_then_resume_both(self):
        turn = self.turn.model_copy(update={"user_input": "有点紧张，放首歌吧，08:00提醒我带卡。"})
        with self.assertRaises(TimeoutError):
            self.attempt(turn, PLAN, MEMORY, MUSIC)
        self.assertEqual([r[2] for r in self.rows()], ["play_music"])
        with self.assertRaises(TimeoutError):
            self.attempt(turn, PLAN, REMINDER)
        completed = self.rows()
        self.assertEqual([r[2] for r in completed], ["play_music", "set_reminder"])
        reply = self.attempt(turn, PLAN, SUPPORT, REVIEW)
        self.assertIn("08:00", reply)
        self.assertEqual(self.rows(), completed)
        self.assertEqual([r["name"] for r in self.model.requests[1]["completed"]], ["play_music", "set_reminder"])

    def test_same_text_is_a_new_action_for_a_new_user_or_turn(self):
        for change in ({}, {"user_id": "b"}, {"turn_id": "different"}):
            reply = self.attempt(self.turn.model_copy(update=change), PLAN, MEMORY, MUSIC, SUPPORT, REVIEW)
            self.assertIn("已为你模拟播放", reply)
            self.assertEqual(len(self.model.requests), 5)
        self.assertEqual(len(self.rows()), 3)
        conflict = self.turn.model_copy(update={"user_input": "换首歌，放音乐。"})
        self.assertEqual(self.attempt(conflict, PLAN), SAFE_REPLY)
        self.assertEqual(len(self.model.requests), 1)

    def test_an_older_receipt_cannot_replay_a_rejected_request(self):
        turn = self.turn.model_copy(update={"user_input": "别在08:00提醒我带伞，请在09:30提醒我带电脑。"})
        with self.assertRaises(TimeoutError):
            self.attempt(turn, PLAN, MEMORY)
        # Older builds could pair arguments from unrelated clauses. Keep the
        # original receipt untouched, but don't present it as a valid action.
        for when, task in [("08:00", "带伞"), ("09:30", "带电脑")]:
            with self.subTest(when=when):
                old = dict(name="set_reminder", arguments={"time": when, "task": task},
                           result="已模拟设置提醒：08:00，带伞。")
                with closing(sqlite3.connect(self.db)) as db, db:
                    db.execute("INSERT OR REPLACE INTO companion_tools VALUES(?,?,?,?)",
                               ("a", "same", "set_reminder", json.dumps(old)))
                before = self.rows()
                corrected = structured("set_reminder", {"time": "09:30", "task": "带电脑"})
                self.assertEqual(self.attempt(turn, PLAN, corrected), SAFE_REPLY)
                self.assertEqual(self.rows(), before)
                self.assertEqual(len(self.model.requests), 1)

    def test_older_receipt_missing_a_negation_is_not_replayed_or_replaced(self):
        turn = self.turn.model_copy(update={"user_input": "请在08:00提醒我不买零食。"})
        with self.assertRaises(TimeoutError):
            self.attempt(turn, PLAN, MEMORY)
        old = dict(name="set_reminder", arguments={"time": "08:00", "task": "买零食"},
                   result="已模拟设置提醒：08:00，买零食。")
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("INSERT INTO companion_tools VALUES(?,?,?,?)", ("a", "same", "set_reminder", json.dumps(old)))
        before = self.rows()
        self.assertEqual(self.attempt(turn, PLAN), SAFE_REPLY)
        self.assertEqual(self.rows(), before)
        self.assertEqual(len(self.model.requests), 1)

    def test_inconsistent_or_corrupt_receipt_never_reaches_the_writer(self):
        with self.assertRaises(TimeoutError):
            self.attempt(self.turn, PLAN, MEMORY, MUSIC)
        for bad in ('{"name":"set_reminder","arguments":{},"result":"wrong"}', "not-json"):
            with self.subTest(bad=bad), closing(sqlite3.connect(self.db)) as db:
                db.execute("UPDATE companion_tools SET receipt=?", (bad,))
                db.commit()
                self.assertEqual(self.attempt(self.turn, PLAN), SAFE_REPLY)
                self.assertEqual(len(self.model.requests), 1)
