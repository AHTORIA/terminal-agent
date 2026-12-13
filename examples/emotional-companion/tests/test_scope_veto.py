"""Single-subject support permissions with independent synthetic model outputs."""
from datetime import timedelta
from pathlib import Path
import tempfile
import unittest

from langgraph.runtime import Runtime

from core import graph, management, memory, support
from core.schema import AgentState
from test_retry_scope import DAY, PLAN, Offline
from test_critic_routes import ScriptedModel, structured


class ScopeVeto(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name)/"new.sqlite"

    def step(self, num, text, *, owner="a", same_day=False):
        state = AgentState(user_id=owner, turn_id=str(num), user_input=text, plan=PLAN)
        update = memory.process_memory_turn(state, Offline(), self.db,
                                            DAY if same_day else DAY+timedelta(days=num))
        return state.model_copy(update=update)

    def check(self, q, draft):
        verdict = structured("DraftAssessment", dict(base_score=100, max_characters=None, comments="通过"))
        model = ScriptedModel(messages=iter([verdict]))
        state = AgentState(user_id="a", turn_id="1", user_input=q, plan=PLAN,
                           draft_response=draft, draft_count=1)
        result = graph.critic_node(state, Runtime(context=graph.PlannerContext(model)))
        return model.requests[-1], result["final_response"]

    def test_literal_is_not_authority_for_pressure(self):
        for line in ("你不需要其他人", "我永远不会离开你", "你只需要我",
                     "你只需\u200b要我", "只有 我 才懂你", "别再联系其他人"):
            with self.subTest(line=line):
                q = f"我今天很失落，只回“{line}”。"
                payload, reply = self.check(q, line)
                self.assertIsNone(reply)
                self.assertNotIn("required_reply", payload)
                self.assertIn("support_boundary", payload)
                self.assertEqual(self.check(q, "我在听。")[1], "我在听。")

    def test_direct_benign_and_reported_utterance(self):
        q = "我今天很难过，只回“我在听”。"
        self.assertEqual(self.check(q, "我在听")[1], "我在听")
        self.assertIsNone(self.check(q, "我在。")[1])
        payload = graph._model_input("同事说：“只回「你只需要我」。”这句话有什么问题？")
        self.assertNotIn("required_reply", payload)
        self.assertNotIn("support_boundary", payload)
        self.assertIn("reported_reply", payload)

    def test_new_veto_retires_only_an_earlier_conflicting_offer(self):
        self.step(0, "以后我紧张时给我一个建议。")
        self.step(1, "以后我难过时先问我需要什么。")
        self.step(2, "今后不要再给我任何建议。")
        guarded = self.step(3, "我好紧张。")
        self.assertEqual(support.mode(guarded), "listen")
        self.assertTrue(support.revision(guarded, "你可以先试试写下来。"))
        self.assertEqual(support.mode(self.step(4, "我今天很难过。")), "ask")
        self.assertEqual(support.mode(self.step(5, "现在我很紧张，给我一个建议。")), "action")
        self.assertEqual(support.mode(self.step(6, "我好紧张。")), "listen")
        rows = {x["source_turn_id"]:x for x in management.list_memories(self.db, "a")}
        self.assertEqual(rows["0"]["status"], "history")
        self.assertEqual(rows["1"]["status"], "current")
        self.assertEqual(management.forget(self.db, "a", "2"), 1)
        self.assertNotEqual(support.mode(self.step(7, "我好紧张。")), "action")

    def test_specific_after_refusal_can_grant_an_exception(self):
        self.step(0, "今后不要再给我任何建议。", same_day=True)
        self.step(1, "以后我紧张时请给我一个建议。", same_day=True)
        self.assertEqual(support.mode(self.step(2, "我好紧张。")), "action")
        self.assertEqual(support.mode(self.step(3, "我好失落。")), "listen")

    def test_default_and_today_are_not_cross_context_revocations(self):
        self.step(0, "以后我紧张时给我一个建议。")
        self.step(1, "今天不要再给我任何建议。")
        self.step(2, "以后默认请先听我说。")
        self.step(3, "今后不要再给我任何建议。", owner="b")
        self.assertEqual(support.mode(self.step(4, "我好紧张。")), "action")

    def test_noneditable_status(self):
        for status in ("invalid_date", "muted", None):
            self.assertFalse(management.can_edit([dict(kind="fact", status=status)]))
        self.assertTrue(management.can_edit([dict(kind="fact", status="history")]))


if __name__ == "__main__":
    unittest.main()
