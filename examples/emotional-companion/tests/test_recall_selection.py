"""Only the selector extracts quotations. A fluent paraphrase is not evidence."""
import unittest

from langgraph.runtime import Runtime

from core.graph import PlannerContext, critic_node, executor_node, route_after_critic
from core.grounding import NO_RECORD
from core.schema import AgentState, MemoryEntity, ResponsePlan
from test_critic_routes import ScriptedModel, structured


class SelectionTests(unittest.TestCase):
    room = "《云阶》的答辩场地改为枫叶厅"
    query = "能再提醒我《云阶》的答辩在哪个厅吗？"

    def state(self, *records):
        return AgentState(
            user_id="a", turn_id="query", user_input=self.query,
            plan=ResponsePlan(intent="核对场地", tone="简洁", steps=["查找"]),
            retrieved_memories=[MemoryEntity(key=f"venue_{i}", source_turn_id=f"t{i}", value=text)
                                for i, text in enumerate(records)],
        )

    def review(self, state, text, count=1, claims=()):
        state = state.model_copy(update={"draft_response": text, "draft_count": count})
        review = structured("VenueAssessment", {
            "base_score": 100, "Fact_Accuracy": 10, "max_characters": None,
            "comments": "通过", "fact_claims": [], "venue_claims": list(claims),
        })
        runtime = Runtime(context=PlannerContext(ScriptedModel(messages=iter([review]))))
        update = critic_node(state, runtime)
        return state.model_copy(update=update)

    def select(self, state, quote, index=0):
        selection = structured("RecallSelection", {"index": index, "quote": quote})
        model = ScriptedModel(messages=iter([selection]))
        update = executor_node(state, Runtime(context=PlannerContext(model)))
        return update["draft_response"]

    def test_unfaithful_selection_gets_one_recheck_for_a_single_verified_venue(self):
        state = self.state(self.room, "《云阶续篇》的答辩场地是秋实厅")
        draft = self.select(state, "《云阶》的答辩定在枫叶厅。")
        self.assertEqual(draft, NO_RECORD)
        retry = self.review(state, draft, claims=[{"venue": "枫叶厅", "evidence_index": 0}])
        self.assertIsNone(retry.final_response)
        self.assertEqual(route_after_critic(retry), "rewrite")
        exact = self.select(retry, "枫叶厅")
        self.assertEqual(exact, "枫叶厅")
        checked = self.review(retry, exact, 2, [{"venue": exact, "evidence_index": 0}])
        self.assertEqual(checked.final_response, exact)
        for index, quote in [(1, "枫叶厅"), (0, "秋实厅"), (None, ""), (0, "云杉厅")]:
            with self.subTest(index=index, quote=quote):
                rejected = self.select(retry, quote, index)
                self.assertEqual(rejected, NO_RECORD)
                # An invalid selection still cannot authorize a guess.
                self.assertEqual(self.review(retry, rejected, 2).final_response, NO_RECORD)

    def test_no_extra_retry_for_uncertain_other_or_multiple_venues(self):
        for rows in ((), ("《云阶》的答辩场地还没定",), ("《云阶》的答辩场地是枫叶厅吗？",),
                     ("《云阶续篇》的答辩场地是枫叶厅",), ("《云阶》的展映场地是枫叶厅",),
                     ("《云阶》的答辩场地是秋实厅或枫叶厅",),
                     (self.room, "《云阶》的答辩场地是秋实厅")):
            with self.subTest(rows=rows):
                self.assertEqual(self.review(self.state(*rows), NO_RECORD).final_response, NO_RECORD)
