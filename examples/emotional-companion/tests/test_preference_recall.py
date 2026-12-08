import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.runtime import Runtime

from core.graph import PlannerContext, build_graph, memory_node
from core.schema import AgentState, MemoryUpdate, ResponsePlan, TurnInput
from test_critic_routes import ScriptedModel, structured


class PreferenceRecallTests(unittest.TestCase):
    plan = ResponsePlan(intent="打招呼", tone="自然", steps=["使用称呼"])
    preferences = {"preferred_name": "青柚七号", "reply_length": "以后回复不超过10字"}

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db = Path(directory.name) / "memory.sqlite3"

    def step(self, user: str, turn: str, facts: dict[str, str], terms: list[str]) -> MemoryUpdate:
        proposal = structured("MemoryProposal", {
            "facts": [{"key": key, "value": value} for key, value in facts.items()],
            "lookup_terms": terms,
        })
        state = AgentState(user_id=user, turn_id=turn, user_input="。".join(facts.values()) or "问好", plan=self.plan)
        model = ScriptedModel(messages=iter([proposal]))
        return memory_node(state, Runtime(context=PlannerContext(model, self.db)))

    def test_always_recall_exact_key_for_same_user(self) -> None:
        self.step("A", "seed", self.preferences, [])
        self.step("B", "seed", {"note": "reply_length"}, [])
        for i, terms in enumerate([[], ["preferred_name"], ["reply_length", "preferred_name"]]):
            hits = self.step("A", str(i), {}, terms)["retrieved_memories"]
            keys = [m.key for m in hits]
            self.assertEqual(keys.count("reply_length"), 1)
            self.assertEqual(hits[0].source_turn_id, "seed")
            self.assertEqual("preferred_name" in keys, "preferred_name" in terms)
        self.assertEqual(self.step("B", "query", {}, [])["retrieved_memories"], [])

    def test_correction_and_replay_preserve_provenance(self) -> None:
        seed = self.step("A", "seed", self.preferences, ["reply_length"])
        self.assertEqual(seed["retrieved_memories"], [])
        original = self.step("A", "query", {}, [])
        corrected = self.step("A", "edit", {"reply_length": "以后不超过20字"}, ["reply_length"])
        self.assertEqual(corrected["retrieved_memories"], [])
        self.assertEqual(self.step("A", "query", {}, []), original)
        latest, = self.step("A", "latest", {}, [])["retrieved_memories"]
        self.assertEqual((latest.value, latest.source_turn_id), ("以后不超过20字", "edit"))

    def test_keep_five_hit_budget_and_normal_order(self) -> None:
        facts = {f"topic_{n}": f"主题{n}" for n in range(6)}
        self.step("A", "seed", {**self.preferences, **facts}, [])
        self.step("B", "seed", facts, [])
        terms = ["主题", "topic_5"]
        ranked = self.step("B", "query", {}, terms)["retrieved_memories"]
        reserved = self.step("A", "query", {}, terms)["retrieved_memories"]
        self.assertEqual([m.key for m in ranked], ["topic_5", "topic_0", "topic_1", "topic_2", "topic_3"])
        self.assertEqual([m.key for m in reserved], ["reply_length", *(m.key for m in ranked[:4])])

    def test_graph_rewrites_only_when_limit_is_active(self) -> None:
        self.step("A", "seed", self.preferences, [])

        class ReviewFixture(ScriptedModel):
            def _generate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
                payload = json.loads(str(messages[-1].content))
                if "draft_response" not in payload:
                    return super()._generate(messages, **kwargs)
                saved = any(m["key"] == "reply_length" for m in payload["retrieved_memories"])
                limit = 50 if "50字" in payload["user_input"] else (10 if saved else None)
                review = structured("DraftAssessment", {"max_characters": limit, "base_score": 95, "comments": "符合问候意图。"})
                return ChatResult(generations=[ChatGeneration(message=review)])

        for turn, question, expected in [("normal", "请问好。", [65, 95]), ("override", "这次可写50字。", [95])]:
            with self.subTest(turn=turn):
                drafts = ["青柚七号，见到你真高兴", "青柚七号，你好！"]
                replies = [structured("ResponsePlan", self.plan.model_dump()),
                           structured("MemoryProposal", {"facts": [], "lookup_terms": ["preferred_name"]}), *drafts]
                events = list(build_graph().stream(
                    TurnInput(user_id="A", turn_id=turn, user_input=question),
                    context=PlannerContext(ReviewFixture(messages=iter(replies)), self.db), stream_mode="updates",
                ))
                reviews = [event["critic"] for event in events if "critic" in event]
                self.assertEqual([r["critic_feedback"].score for r in reviews], expected)
                self.assertEqual(reviews[-1]["final_response"], drafts[len(expected) - 1])
                self.assertEqual(sum("memory" in event for event in events), 1)
