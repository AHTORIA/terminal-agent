"""Scripted model tests for paired histories across the real graph, without HTTP."""
from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from langchain_core.messages import AIMessage

from core.graph import PlannerContext, build_graph
from core.care import deferred_check_in
from core.grounding import recall_question
from core.management import forget
from core.memory import process_memory_turn
from core.purpose import standalone
from core.schema import AgentState, ChatMessage, DataConflict, ResponsePlan, TurnInput
from core.support import GUIDE, unsupported_affect


class Capture:
    def __init__(self, facts=(), terms=(), recall=False):
        self.messages = []
        self.facts, self.terms, self.recall = facts, list(terms), recall

    def capture(self, label, messages):
        self.messages.append((label, tuple(message.content for message in messages)))

    def with_structured_output(self, schema):
        def invoke(messages):
            self.capture(schema.__name__, messages)
            if schema.__name__ == "ResponsePlan":
                return dict(intent="交谈", tone="自然", steps=["回应"], personal_fact_query=self.recall)
            if schema.__name__ == "MemoryProposal":
                return dict(facts=[dict(key=k, value=v) for k, v in self.facts], lookup_terms=self.terms)
            if schema.__name__ == "DraftAssessment":
                return dict(Fact_Accuracy=10, fact_claims=[], max_characters=None,
                            base_score=94, comments="信息可以核验")
            if schema.__name__ == "RecallSelection":
                payload = json.loads(messages[1].content)
                return dict(index=0, quote=payload["records"][0]["value"])
            raise AssertionError(schema)
        return SimpleNamespace(invoke=invoke)

    def invoke(self, messages):
        self.capture("writer", messages)
        return AIMessage(content="说到这一段，我在听。")


class PurposeTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "events.sqlite"
        self.graph = build_graph()

    def turn(self, text, key="", uid="u", tid="a", month=1, terms=(), history=None, ablate="", recall=False):
        model = Capture([(key, text)] if key else [], terms, recall)
        result = self.graph.invoke(TurnInput(user_id=uid, turn_id=tid, user_input=text, chat_history=history or []),
                                   context=PlannerContext(model, self.path, today=date(2025, month, 3), ablate=ablate))
        return result["final_response"], model.messages

    def pair(self, uid, name, mood, kind, ablate=""):
        old = "我在" + name + "排练的时候有点" + mood
        self.turn(old, "episode_" + kind, uid)
        pref = "以后我低落的时候先听我说，尤其是在" + name + "排练之后"
        self.turn(pref, "support_preference", uid, "b", 2)
        history = [ChatMessage(role="user", content=old), ChatMessage(role="assistant", content="还在" + name + "吗？")]
        reply, calls = self.turn("今天我有点低落。", uid=uid, tid="c", month=3, history=history, ablate=ablate)
        self.assertTrue(reply)
        old_reply, _ = self.turn("我一月份提到排练时是什么心情？", uid=uid, tid="d", month=5,
                                 terms=("排练",), recall=True)
        self.assertIn(mood, old_reply)
        return calls

    def test_same_projection_equal_requests_old_story_still_answerable(self):
        left = self.pair("a", "青梧厅", "失落", "stage")
        right = self.pair("b", "北竹苑", "开心", "music")
        self.assertEqual([name for name, _ in left], ["ResponsePlan", "MemoryProposal", "writer", "DraftAssessment"])
        self.assertEqual(left, right)
        self.assertNotIn("青梧厅", repr(left))
        for idx in (2, 3):
            self.assertEqual(json.loads(left[idx][1][1])["support_action"], GUIDE["listen"])
        control = self.pair("c", "湖畔", "失落", "music", "writer_projection")
        self.assertIn("湖畔", repr(control[0]))
        self.assertNotIn("湖畔", repr(control[2]))
        self.assertIn("湖畔", repr(control[3]))

    def test_opposite_support_actions_remain_distinguishable(self):
        signals = []
        for user, pref in (("one", "以后难过时请先听我说"), ("two", "以后难过时给我一个建议")):
            self.turn(pref, uid=user, key="support_preference")
            _, calls = self.turn("今天我有些难过", uid=user, tid="b", month=2)
            signals.append(json.loads(calls[2][1][1])["support_action"])
            self.assertNotIn(pref, repr(calls))
            forget(self.path, user, "a")
            _, calls = self.turn("今天我有些难过", uid=user, tid="c", month=3)
            self.assertNotEqual(json.loads(calls[2][1][1])["support_action"], signals[-1])
        self.assertNotEqual(*signals)

    def test_correction_revokes_cache_and_is_user_scoped(self):
        self.turn("我在宁波上学", "school")
        self.turn("我在成都上学", "school", uid="other")
        self.turn("我的学校在哪里？", tid="b", month=2, terms=("school",), recall=True)
        self.turn("更正，我在厦门上学", "school", tid="c", month=3)
        db = sqlite3.connect(self.path)
        self.addCleanup(db.close)
        self.assertEqual(db.execute("SELECT turn_id FROM memory_turns WHERE user_id='u'").fetchall(), [("c",)])
        self.assertEqual(db.execute("SELECT count(*) FROM memory_turns WHERE user_id='other'").fetchone(), (1,))
        self.assertNotIn("宁波".encode(), b"".join(x[0] for x in db.execute("SELECT result FROM memory_turns")))
        with self.assertRaises(DataConflict):
            self.turn("我在宁波上学", "school")

    def test_cannot_bypass_management_with_graph_or_memory_entry(self):
        for text in ("echo2_" + "k" * 43, "请忘记我说过的地址"):
            calls = Capture()
            with self.assertRaises(ValueError):
                self.graph.invoke(TurnInput(user_id="a", turn_id="s", user_input=text),
                                  context=PlannerContext(calls, self.path))
            state = AgentState(user_id="a", turn_id="s", user_input=text,
                               plan=ResponsePlan(intent="交谈", tone="温和", steps=["回应"]))
            self.assertEqual(process_memory_turn(state, calls, self.path),
                             {"extracted_memories": [], "retrieved_memories": []})
            self.assertFalse(calls.messages)
        self.assertFalse(self.path.exists())

    def test_purpose_masks_only_a_self_contained_turn(self):
        self.assertTrue(standalone("今天我心情不好，请先听我说。"))
        self.assertFalse(standalone("接着上次那件事说，怎么办？"))
        for question in ("我定的长期目标是什么？", "我对排练的感受有什么变化？", "我上个月说过什么？"):
            state = AgentState(user_id="u", turn_id="q", user_input=question)
            self.assertTrue(recall_question(state), question)
            self.assertFalse(standalone(question))
        self.assertFalse(unsupported_affect("我今天很安心", "你说自己很安心。"))
        self.assertTrue(unsupported_affect("我没紧张", "你紧张了。"))
        self.assertTrue(unsupported_affect("我把门关上了", "你现在一定很委屈。"))

    def test_local_checkin_veto_is_independent_of_old_appointments(self):
        # Looking up a deferred task to decide whether to send new feedback to the writer
        # could itself leak its presence, even after symptom and topic strings are stripped.
        s = AgentState(user_id="a", turn_id="z", user_input="今天我有点低落。")
        for output, veto in (("祝你面试顺利。", True), ("你还好吗？", False)):
            self.assertEqual(bool(deferred_check_in(self.path, s, date.today(), output,
                                                    isolated=True)), veto)
        self.assertFalse(self.path.exists())

    def test_stop_overrides_embedded_recall(self):
        self.turn("我在南海路住", "home")
        reply, calls = self.turn("先别提我住在哪儿，今天有点低落。", tid="z", terms=["home"],
                                 recall=True)
        self.assertTrue(reply)
        self.assertNotIn("南海路", repr(calls))
        self.assertNotIn("RecallSelection", [name for name, _ in calls])

    def test_length_limit_survives_but_its_motivation_does_not(self):
        self.turn("以后回复最多75字，因为我在锦城值班", key="reply_length")
        _, calls = self.turn("今天我有点委屈，先听我说。", tid="new", month=4, history=[
            ChatMessage(role="assistant", content="锦城值班累吗？")])
        self.assertNotIn("锦城", repr(calls))
        for i in (2, 3):
            self.assertEqual(json.loads(calls[i][1][1])["reply_length_limit"], "最多75字")


if __name__ == "__main__":
    unittest.main()
