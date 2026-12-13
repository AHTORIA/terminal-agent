"""Offline synthetic regressions for consent, dated cancellations and stale deliveries."""
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from langchain_core.messages import AIMessage

from core.care import (deferred_check_in, delivered_care, followup, is_cancelled,
                       pending_care, upcoming_tasks)
from core.graph import PlannerContext, build_graph
from core.management import forget, get_revision, list_memories, set_care_enabled
from core.memory import process_memory_turn, verify_snapshot
from core.schema import AgentState, DataConflict, ResponsePlan, TurnInput


PLAN = ResponsePlan(intent="交谈", tone="自然", steps=["回应"], care_scope="open_chat")
DAY = date(2025, 12, 31)


class Offline:
    """No extractions. Over-eager planner, deliberately permissive reviewer."""

    def __init__(self, *drafts):
        self.drafts = iter(drafts)

    def with_structured_output(self, schema):
        answers = {
            "ResponsePlan": PLAN.model_dump(),
            "MemoryProposal": dict(facts=[], lookup_terms=["面试", "答辩", "考试"]),
            "DraftAssessment": dict(base_score=100, Fact_Accuracy=10, fact_claims=[],
                                    comments="通过", max_characters=None),
        }
        return SimpleNamespace(invoke=lambda messages: answers[schema.__name__])

    def invoke(self, messages):
        return AIMessage(content=next(self.drafts))


class CareScope(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "care.sqlite3"
        self.sequence = 0

    def state(self, text="我回来啦。", uid="a"):
        self.sequence += 1
        return AgentState(user_id=uid, turn_id=f"t{self.sequence}", user_input=text, plan=PLAN)

    def turn(self, text, uid="a", day=DAY):
        state = self.state(text, uid)
        return state.model_copy(update=process_memory_turn(state, Offline(), self.path, day))

    def pending(self, uid="a", day=DAY):
        return pending_care(self.path, self.state(uid=uid), day)

    def rows(self, uid="a"):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute("""SELECT due_on,value,cancelled FROM companion_tasks t
                                  JOIN memory_facts f USING(user_id,key)
                                  WHERE t.user_id=? ORDER BY due_on,value""", (uid,)).fetchall()

    def test_full_graph_does_not_ask_after_explicit_topic_stop(self):
        graph = build_graph()
        model = Offline("收到。", "好，我听到了。", "欢迎回来。面试怎么样了？", "欢迎回来。")
        ctx = PlannerContext(model, self.path, today=DAY)
        for i, text in enumerate(("我明天参加面试。", "以后不要主动关心我的面试。", "我回来啦。")):
            reply = graph.invoke(TurnInput(user_id="a", turn_id=f"g{i}", user_input=text), context=ctx)
        self.assertEqual(reply["final_response"], "欢迎回来。")
        self.assertEqual(self.rows(), [("2026-01-01", "我明天参加面试", 1)])

    def test_date_scopes_after_midnight_and_plural(self):
        for n, (text, expected) in enumerate((
            ("今天的面试取消了。", [1, 0]),
            ("2026-01-02 的面试取消了。", [0, 1]),
            ("今天和明天的两场面试都取消了。", [1, 1]),
            ("两场面试都取消了。", [1, 1]),
            ("今天的面试延期到明天了。", [1, 0]),
            ("今天和明天的两场面试都不要再关心了。", [1, 1]),
            ("不要再过问明天的面试了。", [0, 1]),
            ("面试取消了。", [0, 0]),  # Ambiguous event, no arbitrary deletion.
            ("昨天的面试取消了。", [0, 0]),
            ("2026-02-30 的面试取消了。", [0, 0]),
            ("明天或者后天的面试取消了。", [0, 0]),
        )):
            uid = f"user{n}"
            with self.subTest(text=text):
                self.turn("我明天参加面试。", uid)
                self.turn("我后天参加面试。", uid)
                now = DAY + timedelta(days=1)
                state = self.turn(text, uid, now)
                self.assertIsNone(pending_care(self.path, state, now))
                self.assertEqual([r[2] for r in self.rows(uid)], expected)
                task = self.pending(uid, now)
                if 0 in expected:
                    self.assertEqual(task.due_on, ("2026-01-01", "2026-01-02")[expected.index(0)])
                    self.assertNotIn("后天", followup(task, now))
                else:
                    self.assertIsNone(task)

    def test_multi_day_assertion_preserves_source_and_matches_each_day(self):
        self.turn("我今天和明天各有一场面试。")
        self.assertEqual(len(self.rows()), 2)
        self.turn("今天的面试取消了。")
        task = self.pending()
        self.assertEqual(task.due_on, "2026-01-01")
        self.assertEqual(task.quote, "我今天和明天各有一场面试")
        self.assertNotIn("今天", followup(task, DAY))
        with closing(sqlite3.connect(self.path)) as db:
            self.assertFalse(is_cancelled(db, "a", task.key))
            self.assertTrue(is_cancelled(db, "a", task.key, for_recall=True, include_withdrawn=False))
        ctx = PlannerContext(Offline("你说过「我今天和明天各有一场面试」。", "欢迎回来。"), self.path, today=DAY)
        reply = build_graph().invoke(TurnInput(user_id="a", turn_id="welcome", user_input="我回来啦。"), context=ctx)
        self.assertNotIn("今天", reply["final_response"])
        self.assertIn("明天的面试", reply["final_response"])

    def test_user_initiated_lookup_distinguishes_a_muted_topic_from_an_event_cancellation(self):
        self.turn("我明天面试。")
        key = self.pending().key
        self.turn("以后不要主动关心我的面试。")
        with closing(sqlite3.connect(self.path)) as db:
            self.assertTrue(is_cancelled(db, "a", key))
            self.assertFalse(is_cancelled(db, "a", key, include_withdrawn=False, for_recall=True))
        news = self.turn("面试取消了。")
        self.assertIsNone(deferred_check_in(self.path, news, DAY, "面试取消了，听起来挺突然。"))
        self.assertEqual(deferred_check_in(self.path, self.state(), DAY, "你明天有面试。"), "你明天有面试。")
        with closing(sqlite3.connect(self.path)) as db:
            self.assertTrue(is_cancelled(db, "a", key, include_withdrawn=False, for_recall=True))

    def test_paired_dates_do_not_cross_activities_or_users(self):
        for uid in ("a", "b"):
            self.turn("我今天面试。我明天面试。我今天答辩。我明天答辩。", uid)
        self.turn("今天的面试和明天的答辩都取消了。")
        self.assertEqual({q for _, q, inactive in self.rows() if inactive}, {"我今天面试", "我明天答辩"})
        self.assertEqual([r[2] for r in self.rows("b")], [0] * 4)
        self.turn("别再关心我的面试和答辩。")
        self.assertIsNone(self.pending())
        self.turn("请恢复主动关心我的答辩。")
        self.assertEqual(self.pending().quote, "我今天答辩")

    def test_past_quotes_denials_and_one_turn_pauses_are_not_permanent(self):
        self.turn("我明天有面试。")
        revision = get_revision(self.path, "a")
        for text in (
            "今天先别问明天的面试。", "这次先别再提面试了。", "我暂时不希望你问面试。",
            "现在先不用关心我的面试。", "我不是让你别再提面试。", "我没有让你停止关心面试。",
            "朋友说，明天的面试取消了。", "我担心面试会取消。", "我没有取消面试。",
            "“以后不要主动关心我的面试”是什么意思？", "如果明天的面试取消了怎么办？",
            "上次我说过不要再提面试。", "要不要取消面试？", "下周的面试取消了。",
            "我不想聊面试了。", "先暂停主动关心我的面试吧。", "等面试结束后再聊。",
            "我明天面试完就跟你说。", "明天是我面试结束的时间。", "我不认为面试取消了。",
            "帮我写一封取消面试的邮件。", "帮我翻译面试取消了。", "面试取消是个误会。",
            "上一次的面试取消了。", "2026/01/05 的面试取消了。", "我不想你不要再关心我的面试。",
        ):
            with self.subTest(text=text):
                state = self.turn(text)
                self.assertIsNone(pending_care(self.path, state, DAY))
                self.assertIsNotNone(self.pending())
                self.assertEqual(get_revision(self.path, "a"), revision)
                self.assertEqual(len(self.rows()), 1)

    def test_resume_does_not_revive_cancelled_event_or_override_global_switch(self):
        self.turn("我明天有面试。")
        self.turn("以后我不希望你再主动关心面试。")
        self.turn("面试取消了。")
        self.turn("请恢复对我面试的主动关怀。")
        self.assertIsNone(self.pending())
        self.turn("面试照常进行。")
        self.assertIsNotNone(self.pending())
        self.turn("以后不要主动关心我的面试。")
        self.turn("面试取消了。")
        self.turn("面试恢复了。")
        self.assertIsNone(self.pending())
        set_care_enabled(self.path, "a", False)
        self.turn("以后可以主动关心我的面试了。")
        self.assertIsNone(self.pending())
        set_care_enabled(self.path, "a", True)
        self.assertIsNotNone(self.pending())

    def test_preexisting_opt_out_applies_to_new_tasks_and_only_explicit_permission_restores(self):
        self.turn("以后别再主动问我的面试。")
        new = self.turn("我明天参加面试。")
        self.assertIsNone(self.pending())
        verify_snapshot(self.path, new, new.extracted_memories)
        revision = get_revision(self.path, "a")
        for text in ("以后别再主动问我的面试。", "我想聊聊面试。", "我现在想告诉你我的面试经过。",
                     "同事说，恢复主动关心面试。", "我没让你恢复主动关心面试。", "恢复主动关心面试吗？",
                     "不要恢复主动关心我的面试。", "我考虑恢复主动关心面试。", "请恢复主动关心面试。别再问面试。"):
            with self.subTest(text=text):
                self.turn(text)
                self.assertIsNone(self.pending())
        self.assertEqual(get_revision(self.path, "a"), revision)
        self.turn("请撤销上次停止主动关心面试的要求。")
        self.assertIsNotNone(self.pending())

    def test_forget_source_releases_only_that_permission_not_a_cancelled_task(self):
        self.turn("我明天面试。我今天答辩。")
        stop = self.turn("以后不要再问我的面试和答辩。")
        self.turn("面试取消了。")
        self.turn("以后别再提考试。", "b")
        controls = [r for r in list_memories(self.path, "a") if r.get("kind") == "control"]
        self.assertEqual({r["value"] for r in controls}, {"不主动关心面试", "不主动关心答辩"})
        self.assertEqual(forget(self.path, "a", stop.turn_id), 2)
        self.assertEqual(self.pending().quote, "我今天答辩")
        self.assertEqual([row[2] for row in self.rows()], [0, 1])
        self.assertTrue(any(r.get("kind") == "control" for r in list_memories(self.path, "b")))
        forget(self.path, "b")
        self.assertFalse(list_memories(self.path, "b"))

    def test_new_refusal_survives_forgetting_first_refusal(self):
        self.turn("我明天参加面试。")
        old = self.turn("以后不要主动关心我的面试。")
        revision = get_revision(self.path, "a")
        newer = self.turn("今后别再提我的面试。")
        self.assertEqual(get_revision(self.path, "a"), revision)
        forget(self.path, "a", old.turn_id)
        controls = [r for r in list_memories(self.path, "a") if r.get("kind") == "control"]
        self.assertEqual([r["source_turn_id"] for r in controls], [newer.turn_id])
        self.assertIsNone(self.pending())
        self.assertEqual(self.rows()[0][2], 1)

    def test_event_count_is_not_blanket_permission_to_cancel_a_third_event(self):
        self.turn("我今天面试。我明天面试。我后天面试。")
        self.turn("两场面试都取消了。")
        self.assertEqual([r[2] for r in self.rows()], [0, 0, 0])
        self.turn("今天和明天的两场面试都取消了。")
        self.assertEqual([r[2] for r in self.rows()], [1, 1, 0])
        self.turn("所有的面试都取消了。")
        self.assertEqual([r[2] for r in self.rows()], [1, 1, 1])

    def test_global_and_specific_scope_do_not_overwrite_each_other(self):
        self.turn("我明天有面试。以后不要主动关心我的答辩。")
        self.assertEqual(self.pending().quote, "我明天有面试")
        self.turn("我今天有答辩。")
        self.turn("以后不要主动关心我。")
        self.assertIsNone(self.pending())
        self.turn("以后可以主动关心我了。")
        self.assertEqual(self.pending().quote, "我明天有面试")
        self.turn("请恢复对我答辩的关心。")
        self.assertEqual(self.pending().quote, "我今天有答辩")

    def test_explicitly_paused_future_date_protects_early_turns(self):
        self.turn("我后天要面试。")
        self.turn("请别再提后天的面试。")
        self.assertEqual(deferred_check_in(self.path, self.state(), DAY, "后天的面试准备好了吗？"),
                         "后天的面试准备好了吗？")
        self.assertIsNone(self.pending(day=DAY + timedelta(days=1)))
        self.assertIsNone(self.pending(day=DAY + timedelta(days=2)))
        self.turn("请恢复主动关心今天的面试。", day=DAY + timedelta(days=2))
        self.assertIsNotNone(self.pending(day=DAY + timedelta(days=2)))

    def test_model_proposed_unlisted_activity_does_not_repeat_stale_relative_days(self):
        quote = "我后天提交设计稿"
        task, = upcoming_tasks(quote, "one", DAY, [quote])
        for offset, day in ((1, "明天"), (2, "今天")):
            prompt = followup(task, DAY + timedelta(days=offset))
            self.assertNotIn("后天", prompt)
            self.assertIn(day, prompt)

    def test_withdrawal_invalidates_old_retries_and_delivery_does_not_spend_budget(self):
        original = self.turn("我今天面试。我明天答辩。")
        hello = self.state()
        interview = pending_care(self.path, hello, DAY)
        self.turn("以后不要再问我的面试。")
        with self.assertRaises(DataConflict):
            process_memory_turn(original, Offline(), self.path, DAY)
        with self.assertRaises(DataConflict):
            delivered_care(self.path, hello.model_copy(update={"care_task": interview}), DAY)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertTrue(is_cancelled(db, "a", interview.key))
            self.assertEqual(db.execute("SELECT count(*) FROM companion_care_days").fetchone()[0], 0)
        authorized = self.pending()
        self.assertEqual(authorized.quote, "我明天答辩")
        state = self.state().model_copy(update={"care_task": authorized})
        allowed = followup(authorized, DAY)
        self.assertIsNone(deferred_check_in(self.path, state, DAY, allowed))
        self.assertEqual(deferred_check_in(self.path, state, DAY, "面试怎么样了？" + allowed), "面试怎么样了？")
        delivered_care(self.path, state, DAY)
        self.turn("请恢复主动关心面试。")
        self.assertIsNone(self.pending())

    def test_quoted_and_ambiguous_plans_do_not_register_with_or_without_proposal(self):
        for text in ("她说：“我明天面试。”", "朋友说，明天参加面试。", "我明天不参加面试。",
                     "我在考虑明天取消面试。", "今天我想继续聊面试。", "我明天或后天面试。",
                     "以后请恢复对我明天面试的主动关怀。", "我明天参加面试，别主动问我。"):
            with self.subTest(text=text):
                self.assertFalse(upcoming_tasks(text, "seed", DAY, ["面试"]))


if __name__ == "__main__":
    unittest.main()
