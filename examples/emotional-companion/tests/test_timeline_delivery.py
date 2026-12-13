"""Exercise the complete approval path for a trend across new graph instances."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from langchain_core.messages import AIMessage
from core.graph import PlannerContext, build_graph
from core.schema import TurnInput


class FixedDialogue:
    def __init__(self, text, recall):
        self.text, self.recall = text, recall
        self.reviewed = []

    def with_structured_output(self, schema):
        def invoke(messages):
            if schema.__name__ == "ResponsePlan":
                return dict(intent="回顾" if self.recall else "陪伴", tone="自然",
                            steps=["回应"], personal_fact_query=self.recall)
            if schema.__name__ == "MemoryProposal":
                return dict(facts=[] if self.recall else [dict(key="mood", value=self.text)],
                            lookup_terms=["mood", "游泳"])
            if schema.__name__ == "DraftAssessment":
                self.reviewed.append(messages[0].content)
                return dict(Fact_Accuracy=10, fact_claims=[], max_characters=None,
                            base_score=95, comments="验证通过")
            raise AssertionError(schema.__name__)
        return SimpleNamespace(invoke=invoke)

    def invoke(self, messages):
        return AIMessage(content="我听到了。")


class TestTimelineDelivery(unittest.TestCase):
    def test_dated_reply_goes_through_critic_after_restart(self):
        with TemporaryDirectory() as tmp:
            memory = Path(tmp) / "memory.sqlite"
            sequence = ["我游泳时特别紧张", "我现在游泳时很放松", "我对游泳的心情有哪些变化？"]
            for month, text in enumerate(sequence, 1):
                model = FixedDialogue(text, month == 3)
                result = build_graph().invoke(
                    TurnInput(user_id="u", turn_id=f"s{month}", user_input=text),
                    context=PlannerContext(model, memory, today=date(2025, month, 11)))
                self.assertTrue(result["final_response"])
            self.assertIn("2025-01-11", result["final_response"])
            self.assertIn("2025-02-11", result["final_response"])
            self.assertLess(result["final_response"].index("紧张"), result["final_response"].index("放松"))
            self.assertIn("recorded_on", model.reviewed[0])
