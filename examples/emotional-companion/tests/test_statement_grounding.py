"""The previous audit's fixed drafts, original citations and independent sentence readings."""
import unittest
from unittest.mock import Mock

from langgraph.runtime import Runtime

from core.graph import PlannerContext, critic_node
from core.schema import AgentState, MemoryEntity, ResponsePlan


class StatementGroundingTests(unittest.TestCase):
    def review(self, draft, rows, citations, readings, *, limit=None, score=100):
        state = AgentState(user_id="synthetic", turn_id="audit", user_input="我想接着聊刚才的事，你听我说。",
                           plan=ResponsePlan(intent="继续倾诉", steps=["倾听"], tone="平和"),
                           retrieved_memories=[MemoryEntity(key=f"row{i}", value=v, source_turn_id="previous")
                                               for i, v in enumerate(rows)], draft_count=1, draft_response=draft)
        content = {"Fact_Accuracy": 10, "max_characters": limit, "base_score": score, "comments": "内容初评",
                   "fact_claims": [{"entity": s, "record_index": i} for s, i in citations]}
        # Fix the two model outputs independently. The content grader can omit an
        # assertion or cite the wrong row even when the sentence reader gets it right.
        result = {"sentences": [{"index": j, "claims": [
            {"text": s, "kind": kind, "record_index": i, "quote": rows[i] if i is not None else ""}
            for s, kind, i in claims]} for j, claims in enumerate(readings)]}
        model = Mock()
        model.with_structured_output.return_value.invoke.side_effect = [content, result]
        return critic_node(state, Runtime(context=PlannerContext(model)))

    def test_missing_assertions_and_question_premises(self):
        rows = ["我在台下听完了发言。", "散场后我才回家。"]
        for draft, readings in [
            ("你攥紧了拳头。那一刻，你最想说什么？", [[("你攥紧了拳头", "assertion", None)], []]),
            ("你喉咙发紧，后来缓过来了吗？", [[("你喉咙发紧", "assertion", None)]]),
            ("你明明很委屈。要不要说说是哪一刻最难受？", [[("你明明很委屈", "assertion", None)], []]),
        ]:
            with self.subTest(draft=draft):
                verdict = self.review(draft, rows, [], readings)
                self.assertIsNone(verdict["final_response"])
                self.assertIn(readings[0][0][0], verdict["critic_feedback"].comments)

    def test_whole_supported_paraphrases(self):
        for draft, row in [
            ("你的声音变得沙哑。", "我说着说着，嗓子就哑了。"),
            ("你在门口站了差不多十分钟。", "我在门口站了大约十分钟。"),
            ("等大家都走了，你才开口。", "大家都走了以后，我才说话。"),
            ("你把消息改了好几次，最后还是没发。", "那条消息我改了好几遍，到最后也没发出去。"),
        ]:
            with self.subTest(draft=draft):
                span = draft[:-1]
                self.assertEqual(self.review(draft, [row], [(span, 0)], [[(span, "assertion", 0)]])["final_response"], draft)

    def test_questions_and_length_are_independent(self):
        for draft, options, limit in [
            ("那会儿更像是发怵，还是有点憋屈？", ["发怵", "憋屈"], None),
            ("那一刻，会不会有点不知所措？", ["不知所措"], None),
            ("要是让你自己选个词，「委屈」和「失落」哪个更贴近？也可以两个都不选。", ["委屈", "失落"], 30),
        ]:
            readings = [[(draft.split("？")[0], "option", None)]] + ([[]] if limit else [])
            with self.subTest(draft=draft):
                verdict = self.review(draft, ["我把门关上就坐下了。"], [(s, None) for s in options],
                                      readings, limit=limit, score=80)
                self.assertEqual(verdict["critic_feedback"].Fact_Accuracy, 10)
                self.assertEqual(verdict["final_response"], None if limit else draft)
                if limit:
                    self.assertEqual(verdict["critic_feedback"].score, 50)

    def test_wrong_citation_cannot_borrow_a_subject_or_drop_negation(self):
        for draft, rows, short, correct in [
            ("你当时把草稿收进了抽屉。", ["我把草稿收进了抽屉。", "台灯一直亮着。"], "把草稿收进了抽屉", 0),
            ("你把耳机放回了书包。", ["我把耳机放回了书包。", "室友也把耳机放回了书包。"], "把耳机放回了书包", 0),
            ("是你先把窗帘拉上的。", ["我站在窗边，没碰窗帘。", "同桌先把窗帘拉上，又坐回了座位。"], "先把窗帘拉上", None),
            ("你急得直跺脚。", ["我就是在原地等。", "我没有急得直跺脚。"], "急得直跺脚", None),
        ]:
            with self.subTest(draft=draft):
                reading = [[(draft[:-1], "assertion", correct)]]
                self.assertIsNone(self.review(draft, rows, [(short, 1)], reading)["final_response"])
                if correct is not None:
                    self.assertEqual(self.review(draft, rows, [(short, correct)], reading)["final_response"], draft)
