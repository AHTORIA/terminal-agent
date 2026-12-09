"""在项目根目录运行 python -m unittest discover -s tests。四个图节点均使用实际实现。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Sequence

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables import RunnableLambda
from langgraph.runtime import Runtime
from pydantic import Field

from core.graph import PlannerContext, build_graph, critic_node
from core.schema import AgentState, CriticFeedback, ResponsePlan, TurnInput


class ScriptedModel(GenericFakeChatModel):
    """仅替换模型服务，保留 LangChain 的结构化结果解析。"""

    requests: list[dict[str, Any]] = Field(default_factory=list)
    # Explicit readings for fact tests. Unrelated routing fixtures contain no
    # personal assertions; keep their scripted scoring and message order intact.
    statement_spans: list[tuple[str, str, str | None]] = Field(default_factory=list)
    standalone: bool = False

    def with_structured_output(self, schema, **kwargs):
        if getattr(schema, "__name__", "") == "TaskScope":
            return RunnableLambda(lambda _: {"standalone": self.standalone})
        if getattr(schema, "__name__", "") == "DraftStatements":
            def extract(messages):
                sentences = json.loads(messages[-1].content)["助手原句"]
                kinds_by_sentence = []
                for sentence in sentences.values():
                    kinds = {mode for span, mode, _ in self.statement_spans if span in sentence}
                    kinds_by_sentence.append("事实" if "assertion" in kinds else "开放问句" if "option" in kinds else "其他")
                return {"kinds": kinds_by_sentence}

            return RunnableLambda(extract)
        if getattr(schema, "__name__", "") != "StatementAudit":
            return super().with_structured_output(schema, **kwargs)

        def read(messages):
            payload = json.loads(messages[-1].content)
            sentence, focus = payload["助手原文"], payload["核对片段"]
            verdict, quote = "未断言", ""
            for span, kind, source in self.statement_spans:
                if span not in sentence or (focus and focus not in span and span not in focus):
                    continue
                if kind == "assertion":
                    if source not in payload["用户原话"]:
                        return {"verdict": "无据", "problem": span, "evidence": ""}
                    verdict, quote = "有据", source
            return {"verdict": verdict, "problem": "", "evidence": quote}

        return RunnableLambda(read)

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> ScriptedModel:
        return self

    def _generate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
        self.requests.append(json.loads(str(messages[-1].content)))
        return super()._generate(messages, **kwargs)


def structured(name: str, fields: dict[str, Any]) -> AIMessage:
    if name in {"DraftAssessment", "VenueAssessment"}:
        fields = {"Fact_Accuracy": 10, "fact_claims": [], **fields}
    return AIMessage(content="", tool_calls=[{"name": name, "args": fields, "id": "test"}])


class CriticRouteTests(unittest.TestCase):
    plan = ResponsePlan(intent="倾诉与室友的分歧", tone="耐心", steps=["回应分歧", "让用户继续讲"])
    turn = TurnInput(user_id="test-user", turn_id="test-turn", user_input="和室友吵架了，先听我说。")

    def assert_path(self, scores: list[int], accepted: bool) -> None:
        drafts = [f"第 {number} 稿正文" for number in range(1, len(scores) + 1)]
        comments = ["删去直接给室友发消息的建议，先回应争执。",
                    "把对室友动机的推断改成用户自己说过的事实。",
                    "删去催促用户和好的句子。"]
        replies: list[AIMessage | str] = [
            structured("ResponsePlan", self.plan.model_dump()),
            structured("MemoryProposal", {"facts": [], "lookup_terms": []}),
        ]
        reviews = []
        for index, (draft, score) in enumerate(zip(drafts, scores)):
            passed = accepted and index == len(scores) - 1
            feedback = CriticFeedback(score=score, comments="回应了争执，也留出了倾诉空间。" if passed else comments[index])
            reviews.append(feedback)
            replies.extend([draft, structured("DraftAssessment", {
                "base_score": score, "max_characters": None, "comments": feedback.comments,
            })])

        graph = build_graph()
        with tempfile.TemporaryDirectory() as directory:
            model = ScriptedModel(messages=iter(replies))
            context = PlannerContext(model, Path(directory) / "trace.sqlite3")
            events = list(graph.stream(self.turn, context=context, stream_mode="updates"))
            # 再从公开 invoke 入口核对调用方可见的最终结果。
            output = graph.invoke(self.turn, context=PlannerContext(
                ScriptedModel(messages=iter(replies)), Path(directory) / "public.sqlite3",
            ))

        self.assertEqual(output, {"final_response": drafts[-1] if accepted else None})
        expected_nodes = ["planner", "memory", "Proactive_Check"] + ["executor", "critic"] * len(scores)
        self.assertEqual([next(iter(event)) for event in events], expected_nodes)
        for index, (draft, feedback) in enumerate(zip(drafts, reviews)):
            write_index = 3 + index * 2
            self.assertEqual(events[write_index]["executor"], {"draft_response": draft, "draft_count": index + 1})
            review_result = events[write_index + 1]["critic"]
            self.assertEqual(review_result["critic_feedback"], feedback)
            self.assertEqual(review_result["final_response"], output["final_response"] if index == len(scores) - 1 else None)
            review_request = model.requests[write_index]
            self.assertEqual(review_request["user_input"], self.turn.user_input)
            self.assertEqual(review_request["plan"], self.plan.model_dump())
            self.assertEqual(review_request["draft_response"], draft)
            if index:
                rewrite_request = model.requests[write_index - 1]
                self.assertEqual(rewrite_request["previous_draft"], drafts[index - 1])
                self.assertEqual(rewrite_request["critic_feedback"], reviews[index - 1].model_dump())

    def test_first_draft_at_threshold(self) -> None:
        self.assert_path([80], accepted=True)

    def test_rewrite_then_pass(self) -> None:
        self.assert_path([79, 80], accepted=True)

    def test_third_rejection_ends_without_reply(self) -> None:
        self.assert_path([79, 79, 79], accepted=False)

    def test_third_draft_can_still_pass(self) -> None:
        self.assert_path([79, 79, 80], accepted=True)

    def test_invalid_feedback_cannot_publish(self) -> None:
        state = AgentState(**self.turn.model_dump(), plan=self.plan, draft_response="当前草稿", draft_count=1)
        for score, comments in [(101, "越界"), ("80", "非整数"), (79, "  "), (80, "  ")]:
            with self.subTest(score=score, comments=comments):
                model = ScriptedModel(messages=iter([structured("DraftAssessment", {
                    "base_score": score, "max_characters": None, "comments": comments,
                })]))
                with self.assertRaises(ValueError):
                    critic_node(state, Runtime(context=PlannerContext(model)))
                self.assertIsNone(state.final_response)

    def test_length_penalty_and_boundary(self) -> None:
        state = AgentState(**self.turn.model_dump(), plan=self.plan, draft_response="好， 收到。", draft_count=1)
        for base, limit, expected in [(95, 4, 65), (100, 4, 70), (20, 4, 0), (95, 5, 95), (95, None, 95)]:
            with self.subTest(base=base, limit=limit):
                result = structured("DraftAssessment", {"max_characters": limit, "base_score": base, "comments": "回应了用户。"})
                update = critic_node(state, Runtime(context=PlannerContext(ScriptedModel(messages=iter([result])))))
                self.assertEqual(update["critic_feedback"].score, expected)
                self.assertEqual(update["final_response"], state.draft_response if expected >= 80 else None)
