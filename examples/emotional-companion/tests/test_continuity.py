"""Counterexamples found during development; no example depends on a held-out answer."""
import sqlite3
import unittest
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from core.care import delivered_care, followup, pending_care, upcoming_tasks
from core.grounding import recall_records, timeline_answer
from core.local_tools import execute_mock
from core.management import care_enabled, forget, get_revision, list_memories, private_turn, set_care_enabled
from core.memory import process_memory_turn, verify_snapshot
from core.schema import AgentState, DataConflict, ResponsePlan
from core.support import mode, revision
from test_critic_routes import ScriptedModel, structured


class ContinuityTests(unittest.TestCase):
    start = date(2026, 1, 1)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "echo.db"

    def turn(self, number, text, key="", value=None, *, query=False, terms=(), user="a", tid=None, scope="skip"):
        state = AgentState(user_id=user, turn_id=tid or str(number), user_input=text,
                           plan=ResponsePlan(intent="交流", tone="自然", steps=["回应"],
                                             personal_fact_query=query, care_scope=scope))
        proposal = structured("MemoryProposal", {
            "facts": [{"key": key, "value": value or text}] if key else [],
            "lookup_terms": list(terms)})
        result = process_memory_turn(state, ScriptedModel(messages=iter([proposal])), self.path,
                                     self.start + timedelta(days=number))
        return state.model_copy(update=result)

    def test_correction_of_history_preserves_present_and_revokes_old_receipts(self):
        self.turn(19, "我在南京工作", "job")
        stale = self.turn(20, "我在哪里工作？", query=True, terms=["job"])
        self.turn(51, "我搬到上海工作", "job")
        correction = self.turn(80, "更正，1月20日我在苏州工作", "job")
        self.assertTrue(correction.extracted_memories[0].historical)
        current = self.turn(81, "我现在在哪里工作？", query=True, terms=["job"])
        old = self.turn(82, "我1月20日在哪里工作？", query=True, terms=["job"])
        self.assertEqual([r.value for r in current.retrieved_memories], ["我搬到上海工作"])
        self.assertEqual([r.value for r in old.retrieved_memories], ["更正，1月20日我在苏州工作"])
        verify_snapshot(self.path, old, old.retrieved_memories)
        with self.assertRaises(DataConflict):
            verify_snapshot(self.path, stale, stale.retrieved_memories)
        with self.assertRaises(DataConflict):
            self.turn(20, "我在哪里工作？", query=True, terms=["job"])

    def test_backfill_is_not_current_and_recorded_date_is_not_event_date(self):
        self.turn(31, "我现在住海边", "home")
        older = self.turn(32, "1月23日我住山上", "home")
        self.assertTrue(older.extracted_memories[0].historical)
        for i, (question, target) in enumerate([("昨天我提到住哪里？", "山上"), ("我目前住哪里？", "海边"),
                                               ("1月23日我住哪里？", "山上")]):
            state = self.turn(33, question, tid=f"q{i}", query=True, terms=["home"])
            self.assertIn(target, state.retrieved_memories[0].value)
        absent = self.turn(34, "我在2月31日住哪里？", query=True, terms=["home"])
        self.assertFalse(absent.retrieved_memories)

    def test_avoid_cross_topic_affect_and_keep_endpoints(self):
        self.turn(0, "以后回复尽量简短", "reply_length")
        self.turn(1, "我对游泳有点紧张", "mood")
        self.turn(2, "我对考研有点焦虑", "mood")
        for i in range(3, 9):
            self.turn(i, f"第{i}天游泳很开心", "mood")
        trend = self.turn(20, "我对游泳的心情有哪些变化？", query=True, terms=["mood"])
        rows = recall_records(trend)
        self.assertEqual([r.source_turn_id for r in rows], ["1", "6", "7", "8"])
        self.assertNotIn("考研", timeline_answer(trend, rows))
        verify_snapshot(self.path, trend, rows)
        unknown = self.turn(21, "我对演讲的感受有什么变化？", query=True, terms=["mood"])
        self.assertFalse(recall_records(unknown))
        alternative = self.turn(22, "我对演讲的态度有什么变化？", query=True, terms=["mood"])
        self.assertFalse(recall_records(alternative))

    def test_short_quote_cannot_erase_newer_year(self):
        self.turn(19, "我在南京工作", "place")
        self.turn(51, "我在上海工作", "place")
        self.turn(80, "更正，1月20日我的工作地点在苏州", "place", "我的工作地点在苏州")
        self.turn(81, "更正，去年1月20日我的工作地点在北京", "place", "北京")
        self.assertEqual([(x["value"], x["status"]) for x in list_memories(self.path, "a")],
                         [("北京", "history"), ("我的工作地点在苏州", "history"), ("我在上海工作", "current")])
        target = self.turn(82, "我去年1月20日在哪里工作？", query=True, terms=["place"])
        self.assertEqual([r.value for r in target.retrieved_memories], ["北京"])

    def test_durable_feedback_is_grounded_and_reversible(self):
        self.turn(1, "以后我难过的时候先听我说")
        self.assertEqual(mode(self.turn(32, "有点难过")), "listen")
        self.turn(33, "以后我难过的时候请给我一个建议")
        self.assertEqual(mode(self.turn(67, "我很难过")), "action")
        self.assertEqual(mode(self.turn(70, "我很难过，先听我说")), "listen")

    def test_relative_order_and_episode_query(self):
        self.turn(0, "我在城北租房", "address")
        self.assertFalse(self.turn(1, "搬家前我住哪里？", query=True, terms=["address"]).retrieved_memories)
        self.turn(8, "我搬到河畔了", "address")
        self.turn(15, "我搬回了山里", "address")
        self.assertEqual(self.turn(20, "最近搬家前我住哪里？", query=True,
                                   terms=["address"]).retrieved_memories[0].source_turn_id, "8")
        for day, text in [(21, "登台时感到紧张"), (24, "登台时有点担心"), (30, "登台时特别放松")]:
            self.turn(day, text, "emotion")
        second = self.turn(40, "第二次登台时的心情？", query=True, terms=["emotion"])
        self.assertEqual(second.retrieved_memories[0].source_turn_id, "24")
        self.turn(43, "去露营时很开心", "emotion")
        episode = self.turn(51, "登台时我的感受如何？", query=True, terms=["emotion"])
        self.assertEqual(episode.retrieved_memories[0].source_turn_id, "30")

    def test_unsupported_claims_do_not_update(self):
        cases = [
            ("我不叫南星", "preferred_name", "南星"),
            ("别叫我南星", "preferred_name", "南星"),
            ("我最喜欢的画是什么？", "art", None),
            ("我室友喜欢围棋", "hobby", "围棋"),
            ("假如我去了南京。我很期待。", "city", None),
            ("今天希望你先听我说，别给我建议", "support_preference", None),
        ]
        for i, (text, key, value) in enumerate(cases):
            with self.subTest(text=text):
                self.assertFalse(self.turn(i, text, key, value).extracted_memories)

    def test_private_and_stale_tool_turns_leave_no_data(self):
        for i, text in enumerate(["请别再记录这个信息", "不要永久保存，我住北京", "我不希望你记住这句话",
                                  "请不要在数据库保存，我明天面试", "这件事我不想被记录，我明天面试"]):
            self.assertTrue(private_turn(text))
            self.assertFalse(self.turn(i, text, "note").extracted_memories)
        self.assertFalse(self.path.exists())
        turn = self.turn(3, "请明天提醒我去参加合唱")
        forget(self.path, "a")
        with self.assertRaises(DataConflict):
            execute_mock(self.path, turn, "set_reminder", {"time": "明天", "task": "参加合唱"})
        self.assertFalse(list_memories(self.path, "a"))
        with self.assertRaises(DataConflict):
            self.turn(3, "请明天提醒我去参加合唱")

    def test_personal_name_lookup_with_missing_model_terms(self):
        self.turn(0, "平时叫我桑果", "preferred_name", "桑果")
        for i, text in enumerate(("你记得我的名字是什么吗？", "我以前告诉过你的称呼是哪个？", "我叫什么？")):
            query = self.turn(45 + i, text, query=True)
            self.assertEqual([r.value for r in query.retrieved_memories], ["桑果"])
        self.assertFalse(self.turn(50, "我的室友叫什么名字？", query=True).retrieved_memories)

    def test_interval_and_referenced_predecessor(self):
        for day, value in ((0, "我在攀岩"), (36, "我在徒步"), (65, "我在骑车"), (100, "我在慢跑")):
            self.turn(day, value, "sport")
        span = self.turn(122, "从2月到3月我分别做了什么运动？", query=True, terms=["sport"])
        self.assertEqual([r.source_turn_id for r in span.retrieved_memories], ["36", "65"])
        earlier = self.turn(123, "在骑车之前我做了什么运动？", query=True, terms=["sport"])
        self.assertEqual([r.source_turn_id for r in earlier.retrieved_memories], ["36"])

    def test_lexical_neighbours_are_not_evidence_for_an_unknown_attribute(self):
        self.turn(1, "我第一学期在小剧场排舞", "dance")
        self.turn(12, "我第二学期在小剧场排舞", "dance")
        self.turn(25, "我这学期在大剧场排舞", "dance")
        query = self.turn(49, "我第一学期时在哪儿排舞？", query=True, terms=["dance"])
        self.assertEqual([r.source_turn_id for r in query.retrieved_memories], ["1"])
        unknown = self.turn(60, "我之前提过小剧场排舞的舞伴是谁吗？", query=True, terms=["partner", "舞伴"])
        self.assertFalse(unknown.retrieved_memories)

    def test_unknown_emotion_word_does_not_split_a_grounded_topic(self):
        self.turn(1, "布展时很紧张", "response")
        self.turn(2, "布展时心里空落落的", "response")
        self.turn(4, "布展时很轻松", "response")
        rows = self.turn(10, "布展的感受有哪些变化？", query=True, terms=["response"])
        self.assertEqual([r.source_turn_id for r in rows.retrieved_memories], ["1", "2", "4"])

    def test_embedded_question_does_not_cancel_a_preference(self):
        self.turn(0, "平时我很累时更希望你先问我需要什么", "support_preference")
        self.assertEqual(mode(self.turn(42, "有点难过")), "ask")

    def test_erasure_removes_postings_receipts_and_does_not_resurrect_history(self):
        self.turn(0, "我养过一只白猫", "pet")
        self.turn(1, "我现在养着橘猫", "pet")
        self.turn(1, "我的小狗叫橘猫", "pet", user="b")
        self.turn(2, "我现在养什么？", query=True, terms=["pet"])
        self.assertEqual(forget(self.path, "a", "1"), 1)
        self.assertTrue(get_revision(self.path, "a"))
        self.assertEqual([r["status"] for r in list_memories(self.path, "a")], ["history"])
        self.assertFalse(self.turn(3, "我现在养什么？", query=True, terms=["pet"]).retrieved_memories)
        with closing(sqlite3.connect(self.path)) as db:
            for stmt in ("SELECT * FROM memory_topics WHERE user_id='a' AND token='橘猫'",
                         "SELECT * FROM memory_turns WHERE user_id='a' AND turn_id='2'",
                         "PRAGMA foreign_key_check"):
                self.assertEqual(db.execute(stmt).fetchall(), [])
        self.assertEqual(len(list_memories(self.path, "b")), 1)

    def test_support_preference_survives_a_question_not_a_change_of_intent(self):
        self.turn(0, "以后我低落时先听我说", "support_preference")
        self.turn(1, "我考试时很紧张", "mood")
        later = self.turn(33, "今天有点低落，能陪我一会儿吗？", terms=["mood"])
        self.assertEqual([r.kind for r in later.retrieved_memories], ["support"])
        self.assertEqual(mode(later), "listen")
        self.assertTrue(revision(later, "你应该振作。"))
        request = self.turn(34, "今天难过，可以给我一个建议吗？")
        self.assertEqual(mode(request), "action")
        pause = self.turn(35, "别再提考试了，能帮我放松吗？", terms=["mood"])
        self.assertFalse(pause.retrieved_memories)

    def test_consent_actor_and_day_budget(self):
        for text in ("我室友明天面试", "我明天面试，不用提醒我", "如果我明天面试",
                     "我明天没有面试", "我明天不用考试", "我明天不参加比赛"):
            self.assertFalse(upcoming_tasks(text, "one", self.start, []))
        self.turn(0, "我明天面试。我明天比赛")
        now = self.start + timedelta(days=1)
        hello = self.turn(1, "我来了")
        task = pending_care(self.path, hello, now)
        self.assertTrue(task)
        self.assertNotIn("明天", followup(task, now))
        delivered_care(self.path, hello.model_copy(update={"care_task": task}), now)
        other = self.turn(1, "我来了", tid="second")
        self.assertIsNone(pending_care(self.path, other, now))
        set_care_enabled(self.path, "a", False)
        self.assertFalse(care_enabled(self.path, "a"))
        self.assertIsNone(pending_care(self.path, hello, now))
        self.assertTrue(care_enabled(self.path, "b"))
