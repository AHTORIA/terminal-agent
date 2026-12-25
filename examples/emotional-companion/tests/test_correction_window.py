"""A writer can commit while another turn is waiting for model I/O."""
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from langgraph.runtime import Runtime

from core.graph import PlannerContext, build_graph, memory_node
from core.grounding import SAFE_REPLY
from core.schema import AgentState, ResponsePlan, TurnInput
from main import run_turn
from test_critic_routes import ScriptedModel, structured


class CorrectionWindowTests(unittest.TestCase):
    plan = ResponsePlan(intent="回忆称呼", tone="自然", steps=["核对记录"], personal_fact_query=True)
    question = TurnInput(user_id="a", turn_id="ask", user_input="你记得我的称呼是什么吗？")

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db = Path(directory.name) / "test.sqlite3"
        self.graph = build_graph()
        self.write("a", "first", "海蓝")

    def write(self, user, turn, name):
        proposal = structured("MemoryProposal", {
            "facts": [{"key": "preferred_name", "value": name}], "lookup_terms": [],
        })
        state = AgentState(user_id=user, turn_id=turn, user_input="以后叫我" + name, plan=self.plan)
        context = PlannerContext(ScriptedModel(messages=iter([proposal])), self.db)
        memory_node(state, Runtime(context=context))

    def ask(self, *, during_review=None, retry=False, name="海蓝", turn=None):
        def replies():
            yield structured("ResponsePlan", self.plan.model_dump())
            if not retry:
                yield structured("MemoryProposal", {"facts": [], "lookup_terms": ["preferred_name"]})
            yield structured("RecallSelection", {"index": 0, "quote": name})
            # Commit from an independent connection after review has already started.
            if during_review:
                during_review()
            yield structured("DraftAssessment", {"base_score": 100, "max_characters": None, "comments": "通过"})

        model = ScriptedModel(messages=replies())
        with redirect_stdout(io.StringIO()):
            reply = run_turn(self.graph, PlannerContext(model, self.db), turn or self.question, False)
        return reply, model.requests

    def test_correction_during_review_prevents_stale_publication(self):
        reply, calls = self.ask(during_review=lambda: self.write("a", "edit", "溪谷"))
        self.assertEqual(calls[-1]["draft_response"], "海蓝")
        self.assertEqual(reply, SAFE_REPLY)
        fresh = self.question.model_copy(update={"turn_id": "fresh"})
        self.assertEqual(self.ask(turn=fresh, name="溪谷")[0], "溪谷")

    def test_retry_does_not_resend_a_superseded_record(self):
        self.assertEqual(self.ask()[0], "海蓝")
        self.write("a", "edit", "溪谷")
        reply, calls = self.ask(retry=True)
        self.assertEqual(reply, SAFE_REPLY)
        self.assertEqual(len(calls), 1)  # Only the planner ran. No stale RecallSelection.
        self.assertNotIn("海蓝", str(calls))

    def test_same_text_with_a_replaced_source_is_not_the_same_evidence(self):
        def change_back():
            self.write("a", "change", "溪谷")
            self.write("a", "restore", "海蓝")

        self.assertEqual(self.ask(during_review=change_back)[0], SAFE_REPLY)

    def test_other_users_and_unchanged_retries_are_unaffected(self):
        self.assertEqual(self.ask(during_review=lambda: self.write("b", "edit", "溪谷"))[0], "海蓝")
        self.assertEqual(self.ask(retry=True)[0], "海蓝")
