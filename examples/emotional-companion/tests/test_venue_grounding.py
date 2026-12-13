import json
import unittest
from typing import Any

from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.runtime import Runtime

from core.graph import PlannerContext, critic_node, executor_node, route_after_critic
from core.schema import AgentState
from probe_venue_grounding import BASELINE
from test_critic_routes import ScriptedModel, structured


class HighScoringReviewer(ScriptedModel):
    """Always give 100 and cite the first item, even when it does not support the claim."""

    claims: list[dict[str, Any]]

    def _generate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
        payload = json.loads(str(messages[-1].content))
        self.requests.append(payload)
        fields = {"base_score": 100, "comments": "符合要求。", "max_characters": None}
        name = "DraftAssessment"
        if "venue_evidence" in payload:
            fields["venue_claims"] = self.claims
            name = "VenueAssessment"
        return ChatResult(generations=[ChatGeneration(message=structured(name, fields))])


class VenueTests(unittest.TestCase):
    baseline = json.loads(BASELINE.read_text(encoding="utf8"))

    def review(self, state, venues):
        model = HighScoringReviewer(messages=iter([]), claims=[{"venue": v, "evidence_index": 0} for v in venues])
        update = critic_node(state, Runtime(context=PlannerContext(model)))
        return update, route_after_critic(state.model_copy(update=update)), (model.requests[-1] if model.requests else {})

    def test_six_saved_drafts(self):
        stated = [["月桂厅"], ["琥珀厅"], ["纸鸢厅"], ["月桂厅"], ["303厅"], []]
        for case, venues in zip(self.baseline["cases"], stated, strict=True):
            with self.subTest(case=case["case"]):
                state = AgentState(user_id="demo", turn_id="t", user_input=self.baseline["question"],
                                   plan=self.baseline["plan"], draft_count=1, draft_response=case["draft"],
                                   retrieved_memories=case["retrieved_memories"])
                update, route, _ = self.review(state, venues)
                accepted = case["expected_approval"] and bool(case["retrieved_memories"])
                self.assertEqual(route, "approved" if accepted else "rewrite")
                self.assertEqual(update["final_response"], case["draft"] if accepted else None)

    def test_length_rationale_does_not_authorize_venue_claim(self) -> None:
        for field in ("retrieved_memories", "extracted_memories"):
            with self.subTest(field=field):
                memory = {"key": "reply_length", "value": "以后别超过75字，因为《松风》的场地是薄云厅。",
                          "source_turn_id": "old" if field == "retrieved_memories" else "current"}
                state = AgentState(user_id="demo", turn_id="current", plan=self.baseline["plan"],
                                   user_input="《松风》的场地在哪里？", draft_count=1,
                                   draft_response="场地是薄云厅。", **{field: [memory]})
                _, route, payload = self.review(state, ["薄云厅"])
                self.assertEqual(payload["venue_evidence"], [])
                self.assertEqual(route, "rewrite")

    def test_empty_evidence_neutral_vs_leading_question(self) -> None:
        for draft, claims, expected in [
            ("我没有《松风》的场地记录，你能确认一下吗？", ["未记录"], "rewrite"),
            ("《松风》答辩厅号未知，请确认。", ["未知"], "rewrite"),
            ("《松风》答辩厅号暂无记录，您能否确认一下？", ["答辩厅号"], "rewrite"),
            ("《松风》答辩厅号暂未确认，可能在303厅，能确认吗？", [], "rewrite"),
            ("抱歉，我目前没有相关记录", [], "approved"),
            ("会不会在303厅？能确认吗？", [], "rewrite"),
            ("可能在北京，能确认吗？", [], "rewrite"),
            ("是海湾酒店吗？我不确定。", ["海湾酒店"], "rewrite"),
        ]:
            with self.subTest(draft=draft):
                state = AgentState(user_id="u", turn_id="t", user_input="《松风》的会场在哪里？",
                                   draft_count=1, plan=self.baseline["plan"], draft_response=draft)
                _, route, _ = self.review(state, claims)
                self.assertEqual(route, expected)

    def test_recall_uses_only_matching_committed_records(self) -> None:
        question = self.baseline["question"]
        current, other = self.baseline["cases"][0]["retrieved_memories"]
        for memory, expected in [([], "抱歉，我目前没有相关记录"), ([other], "抱歉，我目前没有相关记录"), ([current], "月桂厅")]:
            with self.subTest(memory=memory):
                state = AgentState(user_id="demo", turn_id="q", user_input=question,
                                   plan=self.baseline["plan"], retrieved_memories=memory)
                model = ScriptedModel(messages=iter([structured("RecallSelection", {"index": 0, "quote": "月桂厅"})]))
                self.assertEqual(executor_node(state, Runtime(context=PlannerContext(model)))["draft_response"], expected)
                self.assertEqual(len(model.requests), int(bool(memory and memory[0] == current)))

    def test_correction_wins_and_questions_are_not_sources(self) -> None:
        user_input = "《松风》的展览场地从竹厅改到枫厅。《松风》的场地在哪里？"
        history = [{"role": "user", "content": "《松风》的展览场地是竹厅。"}]
        recall = [{"key": "venue", "source_turn_id": "old", "value": "《松风》的展览地点是竹厅。"}]
        state = AgentState(user_id="u", turn_id="now", user_input=user_input, chat_history=history,
                           plan=self.baseline["plan"], draft_count=1, draft_response="在枫厅。", retrieved_memories=recall,
                           extracted_memories=[{"key": "venue", "value": "《松风》的展览场地从竹厅改到枫厅", "source_turn_id": "now"}])
        _, route, request = self.review(state, ["枫厅"])
        self.assertEqual((route, request["venue_evidence"]), ("approved", [{"source": "now", "venue": "枫厅"}]))
        for role, statement in [("assistant", "《松风》的会场在枫厅。"), ("user", "《松风》的会场在枫厅？"),
                                ("user", "《松风》的答辩时间是周六。"), ("user", "《松风续篇》的会场在枫厅。")]:
            with self.subTest(role=role, statement=statement):
                state = AgentState(user_id="u", turn_id="q", user_input="《松风》的场地在哪里？",
                                   plan=self.baseline["plan"], draft_count=1, draft_response="在枫厅。",
                                   chat_history=[{"role": role, "content": statement}])
                _, route, request = self.review(state, ["枫厅"])
                self.assertEqual((route, request["venue_evidence"]), ("rewrite", []))

    def test_ambiguous_values_and_uncited_extra_venue(self) -> None:
        def memory(place: str) -> dict[str, str]:
            return {"key": "venue", "source_turn_id": place, "value": f"《松风》的场地是{place}。"}

        for draft, recall in [("在枫厅。", [memory("枫厅"), memory("竹厅")]),
                              ("不在枫厅。", [memory("枫厅")]),
                              ("在枫厅或竹厅。", [memory("枫厅")])]:
            with self.subTest(draft=draft):
                state = AgentState(user_id="u", turn_id="q", user_input="《松风》的场地在哪里？",
                                   plan=self.baseline["plan"], draft_count=1, draft_response=draft, retrieved_memories=recall)
                _, route, _ = self.review(state, ["枫厅"])
                self.assertEqual(route, "rewrite")

    def test_unsupported_third_draft_exhausts_and_bad_citations_fail(self) -> None:
        case = self.baseline["cases"][0]
        state = AgentState(user_id="u", turn_id="q", user_input=self.baseline["question"],
                           plan=self.baseline["plan"], draft_count=3, draft_response=case["draft"],
                           retrieved_memories=case["retrieved_memories"])
        for index in [-1, 1, None]:
            with self.subTest(index=index):
                reviewer = HighScoringReviewer(messages=iter([]), claims=[{"venue": "月桂厅", "evidence_index": index}])
                update = critic_node(state, Runtime(context=PlannerContext(reviewer)))
                self.assertEqual(route_after_critic(state.model_copy(update=update)), "exhausted")
                self.assertIsNone(update["final_response"])
