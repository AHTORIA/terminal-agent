"""A dated task keeps its calendar day even after the user's 'tomorrow' has passed."""
import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from datetime import date
from pathlib import Path

from langgraph.runtime import Runtime

from core.graph import PlannerContext, build_graph, critic_node, memory_node
from core.grounding import NO_RECORD, SAFE_REPLY
from core.schema import AgentState, ResponsePlan, TurnInput
from main import run_turn
from test_critic_routes import ScriptedModel, structured


class CalendarRecallTests(unittest.TestCase):
    plan = ResponsePlan(intent="确认面试日期", steps=["核对日期"], tone="自然", personal_fact_query=True)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "memory.sqlite3"
        self.graph = build_graph()

    def write(self, when, text, user="a"):
        data = structured("MemoryProposal", {"facts": [], "lookup_terms": []})
        ctx = PlannerContext(ScriptedModel(messages=iter([data])), self.db, today=when)
        state = AgentState(user_id=user, turn_id="seed", user_input=text, plan=self.plan)
        return memory_node(state, Runtime(context=ctx))

    def ask(self, when, quote, *, key="ask", user="a", retry=False):
        script = [structured("ResponsePlan", self.plan.model_dump())]
        if not retry:
            script.append(structured("MemoryProposal", {"facts": [], "lookup_terms": ["面试"]}))
        script.extend([structured("RecallSelection", {"index": 0, "quote": quote}),
                       structured("DraftAssessment", {"base_score": 100, "max_characters": None, "comments": "通过"})])
        model = ScriptedModel(messages=iter(script))
        turn = TurnInput(user_id=user, turn_id=key, user_input="你记得我之前说的面试是什么时候吗？")
        with redirect_stdout(io.StringIO()):
            answer = run_turn(self.graph, PlannerContext(model, self.db, today=when), turn, False)
        return answer, model.requests

    def greet(self, when, key="hello"):
        model = ScriptedModel(messages=iter([
            structured("ResponsePlan", {"intent": "问候", "tone": "温和", "steps": ["回应"]}),
            structured("MemoryProposal", {"facts": [], "lookup_terms": []}),
            "欢迎回来。",
            structured("DraftAssessment", {"base_score": 100, "max_characters": None, "comments": "通过"}),
        ]))
        turn = TurnInput(user_id="a", turn_id=key, user_input="我回来啦。")
        with redirect_stdout(io.StringIO()):
            return run_turn(self.graph, PlannerContext(model, self.db, today=when), turn, False), model.requests

    def test_proactive_check_in_also_anchors_yesterdays_relative_quote(self):
        self.write(date(2026, 12, 31), "我明天面试。")
        reply, requests = self.greet(date(2027, 1, 1))
        self.assertIn("你当时说「我明天面试」，原定日期是 2027-01-01。", reply)
        self.assertIn("2027-01-01", requests[-1]["evidence"][0]["value"])
        self.assertEqual(self.greet(date(2027, 1, 1), "later")[0], "欢迎回来。")
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("SELECT delivered_turn FROM companion_tasks").fetchone(), ("hello",))

    def test_ambiguous_plan_does_not_prompt_or_hide_a_different_valid_check_in(self):
        self.write(date(2026, 12, 8), "我今天或明天面试。我明天答辩。")
        answer, _ = self.greet(date(2026, 12, 8))
        self.assertIn("答辩", answer)
        self.assertNotIn("面试", answer)
        self.assertEqual(self.greet(date(2026, 12, 8), "again")[0], "欢迎回来。")
        with closing(sqlite3.connect(self.db)) as db:
            rows = db.execute("SELECT delivered_turn FROM companion_tasks ORDER BY due_on").fetchall()
        self.assertEqual(rows, [(None,), ("hello",)])

    def test_changed_date_is_not_announced_or_marked_as_delivered(self):
        self.write(date(2026, 12, 8), "我明天面试。")
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("UPDATE companion_tasks SET due_on='2026-12-10'")
        self.assertEqual(self.greet(date(2026, 12, 9))[0], "欢迎回来。")
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("SELECT delivered_turn FROM companion_tasks").fetchone(), (None,))

    def test_a_concurrent_date_change_invalidates_even_a_high_scoring_review(self):
        self.write(date(2026, 12, 8), "我明天面试。")

        def replies():
            yield structured("ResponsePlan", self.plan.model_dump())
            yield structured("MemoryProposal", {"facts": [], "lookup_terms": ["面试"]})
            yield structured("RecallSelection", {"index": 0, "quote": "我明天面试"})
            with closing(sqlite3.connect(self.db)) as db, db:
                db.execute("UPDATE companion_tasks SET due_on='2026-12-15'")
            yield structured("DraftAssessment", {"base_score": 100, "max_characters": None, "comments": "通过"})

        ctx = PlannerContext(ScriptedModel(messages=replies()), self.db, today=date(2026, 12, 12))
        turn = TurnInput(user_id="a", turn_id="ask", user_input="我之前的面试是哪天？")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(run_turn(self.graph, ctx, turn, False), SAFE_REPLY)

    def test_new_day_and_retry_use_the_committed_date_without_rewriting_quotes(self):
        self.write(date(2026, 12, 31), "我明天面试。")
        self.assertEqual(self.ask(date(2026, 12, 31), "我明天面试")[0], "我明天面试")
        for when, key in ((date(2027, 1, 1), "ask"), (date(2027, 1, 5), "fresh")):
            with self.subTest(when=when):
                answer, calls = self.ask(when, "我明天面试", key=key, retry=key == "ask")
                self.assertEqual(answer, "你当时说「我明天面试」，原定日期是 2027-01-01。")
                row, = next(p["records"] for p in calls if "records" in p)
                self.assertEqual(row["value"], "我明天面试")
                self.assertEqual(row["source_turn_id"], "seed")
                self.assertEqual(calls[-1]["evidence"], [{**row, "value": answer}])
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("SELECT value FROM memory_facts").fetchone(), ("我明天面试",))
            for raw, in db.execute("SELECT result FROM memory_turns"):
                update = json.loads(raw)
                fact, = update["extracted_memories"] + update["retrieved_memories"]
                self.assertEqual(fact["value"], "我明天面试")

    def test_selection_must_quote_the_original_before_a_date_can_be_rendered(self):
        self.write(date(2026, 12, 8), "我明天面试。")
        for i, quote in enumerate(("2026-12-09", "后天", "你记得我之前说的面试是什么时候吗？", "")):
            self.assertEqual(self.ask(date(2026, 12, 12), quote, key=str(i))[0], NO_RECORD)
        self.assertEqual(self.ask(date(2026, 12, 12), "明天")[0],
                         "你当时说「我明天面试」，原定日期是 2026-12-09。")

    def test_review_checks_the_new_date_even_if_the_model_endorses_a_stale_draft(self):
        rows = self.write(date(2026, 12, 8), "我明天面试。")["extracted_memories"]
        for draft, approved in (("我明天面试", False), ("2026-12-10", False), ("2026-12-09", False),
                                ("你当时说「我明天面试」，原定日期是 2026-12-09。", True)):
            with self.subTest(draft=draft):
                turn = AgentState(user_id="a", turn_id="ask", plan=self.plan, stored_turn=True,
                                  user_input="之前说的面试是什么时候？", retrieved_memories=rows,
                                  draft_response=draft, draft_count=1)
                verdict = structured("DraftAssessment", {
                    "base_score": 100, "max_characters": None, "comments": "通过",
                })
                ctx = PlannerContext(ScriptedModel(messages=iter([verdict])), self.db, today=date(2026, 12, 9))
                review = critic_node(turn, Runtime(context=ctx))
                self.assertEqual(review["critic_feedback"].approved, approved)
                self.assertEqual(review["final_response"], draft if approved else None)
                self.assertEqual(rows[0].value, "我明天面试")

    def test_multiple_dates_are_not_silently_bound_to_one_task(self):
        self.write(date(2026, 12, 8), "我明天或后天面试。")
        answer, calls = self.ask(date(2026, 12, 12), "明天")
        self.assertEqual(answer, SAFE_REPLY)
        self.assertFalse(any("records" in p for p in calls))

    def test_leap_day_and_distinct_users(self):
        self.write(date(2028, 2, 27), "我后天面试。")
        self.write(date(2028, 2, 28), "我今天面试。", "b")
        for user, due, quote in (("a", "2028-02-29", "后天"), ("b", "2028-02-28", "今天")):
            with self.subTest(user=user):
                self.assertEqual(self.ask(date(2028, 3, 1), quote, user=user)[0],
                                 f"你当时说「我{quote}面试」，原定日期是 {due}。")

    def test_absolute_dates_are_unchanged(self):
        self.write(date(2026, 12, 8), "我2026-12-09面试。")
        self.assertEqual(self.ask(date(2026, 12, 12), "我2026-12-09面试")[0], "我2026-12-09面试")

    def test_a_changed_date_cannot_license_an_invented_answer(self):
        self.write(date(2026, 12, 8), "我明天面试。")
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("UPDATE companion_tasks SET due_on='2026-12-18'")
        answer, calls = self.ask(date(2026, 12, 10), "2026-12-18")
        self.assertEqual(answer, SAFE_REPLY)
        self.assertFalse(any("records" in p for p in calls))
