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

    def test_same_title_different_events_do_not_conflict_or_prove_each_other(self):
        screening = "《云阶》的展映场地是海棠厅"
        state = self.state(screening, self.room)
        # Both facts may have been extracted from a single user turn.
        state.retrieved_memories[1] = state.retrieved_memories[1].model_copy(update={"source_turn_id": "t0"})
        for phase in ("retrieved", "extracted"):
            with self.subTest(phase=phase):
                if phase == "extracted":
                    state = state.model_copy(update={"extracted_memories": state.retrieved_memories,
                                                     "retrieved_memories": []})
                # Index zero is the first *eligible* row. The venue audit has
                # its own scoped indices, separate from general fact citations.
                self.assertEqual(self.select(state, "枫叶厅"), "枫叶厅")
                self.assertEqual(self.select(state, "海棠厅"), NO_RECORD)
                good = self.review(state, "枫叶厅", claims=[{"venue": "枫叶厅", "evidence_index": 0}])
                self.assertEqual(good.final_response, "枫叶厅")
                self.assertEqual(route_after_critic(self.review(state, NO_RECORD)), "rewrite")
        for row in (screening, "《云阶》的展映改在海棠厅"):
            with self.subTest(row=row):
                wrong = self.state(row)
                self.assertEqual(self.select(wrong, "海棠厅"), NO_RECORD)
                report = self.review(wrong, "海棠厅", claims=[{"venue": "海棠厅", "evidence_index": 0}])
                self.assertIsNone(report.final_response)
                self.assertEqual(self.review(wrong, NO_RECORD).final_response, NO_RECORD)

    def test_event_identity_comes_from_the_venue_field_not_a_closed_vocabulary(self):
        for label in ("研讨会", "配音试录", "彩排"):
            with self.subTest(label=label):
                other = f"《云阶》的{label}场地是海棠厅"
                q = f"《云阶》的{label}在哪个厅？"
                state = self.state(self.room, other).model_copy(update={"user_input": q})
                self.assertEqual(self.select(state, "海棠厅"), "海棠厅")
                self.assertEqual(self.select(state, "枫叶厅"), NO_RECORD)
                right = self.review(state, "海棠厅", claims=[{"venue": "海棠厅", "evidence_index": 0}])
                self.assertEqual(right.final_response, "海棠厅")
                wrong = self.state(self.room).model_copy(update={"user_input": q})
                self.assertIsNone(self.review(wrong, "枫叶厅",
                                             claims=[{"venue": "枫叶厅", "evidence_index": 0}]).final_response)
                self.assertEqual(self.review(wrong, NO_RECORD).final_response, NO_RECORD)
                self.assertEqual(self.select(self.state(other), "海棠厅"), NO_RECORD)

    def test_extra_format_instruction_cannot_relax_the_event_check(self):
        for query in ("《云阶》的彩排场地在哪里？请只回答地点。", "《云阶》的彩排在哪，简短回答。"):
            with self.subTest(query=query):
                state = self.state(self.room).model_copy(update={"user_input": query})
                self.assertEqual(self.select(state, "枫叶厅"), NO_RECORD)
                self.assertIsNone(self.review(state, "枫叶厅",
                                             claims=[{"venue": "枫叶厅", "evidence_index": 0}]).final_response)

    def test_negative_hypothetical_and_historical_moves_do_not_set_a_current_venue(self):
        for text in ("《云阶》的答辩场地没改到枫叶厅", "《云阶》的答辩场地并未改为枫叶厅",
                     "《云阶》的答辩场地从未改到枫叶厅", "《云阶》的答辩地点从来没有改为枫叶厅",
                     "《云阶》的答辩场地不能改为枫叶厅", "《云阶》的答辩场地若改为枫叶厅",
                     "《云阶》的答辩地点没有从海棠厅改到枫叶厅", "原先《云阶》的答辩场地是枫叶厅"):
            with self.subTest(text=text):
                state = self.state(text)
                check = self.review(state, "枫叶厅", claims=[{"venue": "枫叶厅", "evidence_index": 0}])
                self.assertIsNone(check.final_response)
                self.assertEqual(self.review(state, NO_RECORD).final_response, NO_RECORD)

    def test_recheck_reads_the_event_label_only_in_its_own_slot(self):
        for text in ("《云阶》的答辩场地从竹厅改到枫叶厅", "《云阶》的答辩地点是第一会议厅",
                     "《云阶》的答辩地点是枫叶厅，会议材料请自备"):
            with self.subTest(text=text):
                self.assertEqual(route_after_critic(self.review(self.state(text), NO_RECORD)), "rewrite")
        for row in ("《云阶》的展映地点是海棠厅", "《云阶》的展映时间是周三。《云阶》的展映场地是海棠厅"):
            state = self.state(row).model_copy(update={"user_input": "《云阶》的答辩在哪？"})
            self.assertEqual(self.select(state, "海棠厅"), NO_RECORD)

    def test_generic_or_conflicting_venues_remain_ambiguous(self):
        claim = [{"venue": "枫叶厅", "evidence_index": 0}]
        for other, query in [("《云阶》的答辩场地是海棠厅", self.query),
                             ("《云阶》的场地是海棠厅", self.query),
                             ("《云阶》的展映场地是海棠厅", "《云阶》的场地在哪里？"),
                             ("《云阶》的展映场地是海棠厅", "《云阶》的答辩在哪个厅？展映呢？"),
                             ("《云阶》的展映场地是海棠厅", "《云阶》的展映和答辩在哪个厅？")]:
            with self.subTest(other=other, query=query):
                state = self.state(self.room, other).model_copy(update={"user_input": query})
                self.assertIsNone(self.review(state, "枫叶厅", claims=claim).final_response)
                self.assertEqual(self.review(state, NO_RECORD).final_response, NO_RECORD)

    def test_no_extra_retry_for_uncertain_other_or_multiple_venues(self):
        for rows in ((), ("《云阶》的答辩场地还没定",), ("《云阶》的答辩场地是枫叶厅吗？",),
                     ("《云阶续篇》的答辩场地是枫叶厅",), ("《云阶》的展映场地是枫叶厅",),
                     ("《云阶》的答辩场地是秋实厅或枫叶厅",),
                     (self.room, "《云阶》的答辩场地是秋实厅")):
            with self.subTest(rows=rows):
                self.assertEqual(self.review(self.state(*rows), NO_RECORD).final_response, NO_RECORD)
