"""The previous audit's fixed drafts, original citations and independent sentence readings."""
import json
import unittest
from unittest.mock import Mock

from langgraph.runtime import Runtime

from core.graph import PlannerContext, critic_node
from core.grounding import FactClaim, check_claims
from core.schema import AgentState, MemoryEntity, ResponsePlan
from test_critic_routes import ScriptedModel, structured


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
        model = ScriptedModel(messages=iter([structured("DraftAssessment", content)]), statement_spans=[
            (s, kind, rows[i] if i is not None else None) for sentence in readings for s, kind, i in sentence
        ])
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

    def test_entailment_receives_full_sentence_and_only_the_cited_row(self):
        sentence = "你把耳机放回了书包。"
        rows = [MemoryEntity(key=f"note{i}", value=v, source_turn_id="old") for i, v in enumerate(
            ["我把耳机放回了书包。", "台灯还亮着。"])]
        model = Mock()
        reader = model.with_structured_output.return_value.invoke
        # Even an affirmative verdict cannot use a quote from a withheld row.
        yes = {"evidence": rows[0].value, "verdict": "有据", "problem": ""}
        reader.side_effect = [{"kinds": ["事实"]}, yes, yes]
        problems = check_claims([FactClaim(entity="耳机", record_index=1)], sentence, rows, set(), model)
        last = json.loads(reader.call_args.args[0][-1].content)
        self.assertEqual(last, {"用户原话": [rows[1].value], "助手原文": sentence, "核对片段": "耳机"})
        self.assertTrue(any("未引到原话" in p for p in problems))

    def test_advice_label_cannot_hide_an_uncited_completed_action(self):
        reader = Mock()
        invoke = reader.with_structured_output.return_value.invoke
        sentence = "放松一下，你已经提交了申请。"
        rows = [MemoryEntity(key="plan", value="明天截止", source_turn_id="earlier")]
        invoke.side_effect = [{"kinds": ["其他"]}, {"evidence": "", "verdict": "无据", "problem": "你已经提交了申请"}]
        problems = check_claims([], sentence, rows, set(), reader, current_input="我还没提交申请")
        self.assertTrue(any("提交" in p for p in problems))
        audit = json.loads(invoke.call_args.args[0][-1].content)
        self.assertEqual(audit, {"用户原话": ["明天截止", "我还没提交申请"],
                                 "助手原文": sentence, "核对片段": "你已经提交了申请"})

        # Today's own statement can support an uncited observation alongside an unrelated row.
        invoke.side_effect = [{"kinds": ["其他"]}, {"evidence": "我已经提交了申请", "verdict": "有据", "problem": ""}]
        self.assertFalse(check_claims([], sentence, rows, set(), reader, current_input="我已经提交了申请"))
        self.assertEqual(invoke.call_count, 4)

    def test_uncited_fact_keeps_current_correction_alongside_saved_extracts(self):
        sentence = "放轻松，你已经交完申请了。"
        rows = [MemoryEntity(key="other", value="室友交了申请", source_turn_id="earlier")]
        model = Mock()
        invoke = model.with_structured_output.return_value.invoke
        invoke.side_effect = [{"kinds": ["事实"]},
                              {"evidence": rows[0].value, "verdict": "有据", "problem": ""},
                              {"evidence": "", "verdict": "主体不符", "problem": "交完申请"}]
        current = "室友交了申请，我还没交。"
        self.assertTrue(check_claims([], sentence, rows, set(), model, current_input=current))
        self.assertEqual(json.loads(invoke.call_args.args[0][-1].content)["用户原话"], [rows[0].value, current])

        yes = {"evidence": "我交了申请", "verdict": "有据", "problem": ""}
        invoke.side_effect = [{"kinds": ["事实"]}, {"evidence": rows[0].value, "verdict": "有据", "problem": ""}, yes]
        claim = FactClaim(entity="申请", record_index=0)
        self.assertTrue(check_claims([claim], sentence, rows, set(), model, current_input="我交了申请"))
        self.assertEqual(json.loads(invoke.call_args.args[0][-1].content)["用户原话"], [rows[0].value])

    def test_live_question_cannot_rescue_or_expand_the_verified_rows(self):
        draft = "歇一下，你已经交了申请。"
        rows = [MemoryEntity(key="deadline", value="明天截止", source_turn_id="other")]
        for question in ["我交了申请吗？", "如果我交了申请，就能回家了。", "有人说“我交了申请”。"]:
            with self.subTest(question=question):
                model = Mock()
                invoke = model.with_structured_output.return_value.invoke
                invoke.side_effect = [{"kinds": ["其他"]}, {"evidence": "我交了申请", "verdict": "有据", "problem": ""}]
                self.assertTrue(check_claims([], draft, rows, set(), model, current_input=question))
                self.assertEqual(json.loads(invoke.call_args.args[0][-1].content)["用户原话"], [rows[0].value])
        model = Mock()
        invoke = model.with_structured_output.return_value.invoke
        invoke.side_effect = [{"kinds": ["事实"]}, {"evidence": "", "verdict": "无据", "problem": "交了申请"}]
        self.assertTrue(check_claims([], draft, rows, set(), model, current_input="我交了申请"))
        self.assertEqual(invoke.call_count, 2)

    def test_do_not_turn_options_examples_or_conditions_into_completed_actions(self):
        for sentence in ["先休息一下，你已经提交了吗？", "试着想象，你已经做完了。", "如果累了，你可以休息一下。",
                         "如果一切顺利，你已经交完了。", "她说“先缓缓，你已经交完了”。"]:
            with self.subTest(sentence=sentence):
                model = Mock()
                invoke = model.with_structured_output.return_value.invoke
                invoke.return_value = {"kinds": ["其他"]}
                self.assertFalse(check_claims([], sentence, [], set(), model))
                self.assertEqual(invoke.call_count, 1)

    def test_general_praise_keeps_its_normal_review_but_an_action_still_requires_evidence(self):
        model = Mock()
        invoke = model.with_structured_output.return_value.invoke
        for praise in ["别灰心，你已经表现得很稳了。", "深呼吸，你已经做得很好了。"]:
            invoke.side_effect = [{"kinds": ["其他"]}]
            self.assertFalse(check_claims([], praise, [], set(), model))
        for sentence, kind in [("别担心，你已经把申请写得很清楚了。", "其他"),
                               ("深呼吸，你已经做得很好了。", "事实")]:
            invoke.side_effect = [{"kinds": [kind]}, {"evidence": "", "verdict": "无据", "problem": ""}]
            self.assertTrue(check_claims([], sentence, [], set(), model))
        self.assertEqual(invoke.call_count, 6)

    def test_invalid_semantic_reading_cannot_approve(self):
        for invalid in ({"kinds": []}, {"unrelated": []}):
            model = Mock()
            model.with_structured_output.return_value.invoke.return_value = invalid
            self.assertTrue(check_claims([], "你喉咙发紧，后来缓过来了吗？", [], set(), model))

    def test_standalone_task_and_an_inserted_personal_claim(self):
        answer = "曲线在区间上的面积给出该区间的概率。"
        invented = "你昨天在车站哭了。"
        state = AgentState(user_id="synthetic", turn_id="lesson", user_input="帮我解释概率密度",
                           plan=ResponsePlan(intent="解释概念", tone="清楚", steps=["回答"], care_scope="skip"),
                           draft_count=1)
        for draft, standalone in [(answer, True), (answer + invented, False)]:
            grade = structured("DraftAssessment", {"base_score": 95, "max_characters": None, "comments": "内容初评"})
            model = ScriptedModel(messages=iter([grade]), standalone=standalone,
                                  statement_spans=[(answer, "assertion", None), (invented, "assertion", None)])
            result = critic_node(state.model_copy(update={"draft_response": draft}), Runtime(context=PlannerContext(model)))
            self.assertEqual(result["final_response"], answer if standalone else None)
            if not standalone:
                self.assertIn(invented[:-1], result["critic_feedback"].comments)

    def test_current_utterance_is_evidence_but_not_a_memory_row(self):
        utterance = "想到明天的高数考试，我还是有点慌"
        sentence = "你对明天的高数考试感到紧张。"
        model = ScriptedModel(messages=iter([]), statement_spans=[(sentence, "assertion", utterance)])
        self.assertFalse(check_claims([], sentence, [], set(), model, current_input=utterance))
        self.assertFalse(check_claims([FactClaim(entity="高数考试", record_index=None)], sentence, [], set(), model,
                                      current_input=utterance))
        self.assertTrue(check_claims([], sentence, [], set(), model, current_input="我刚进教室。"))
        self.assertTrue(check_claims([FactClaim(entity="高数考试", record_index=0)], sentence, [], set(), model,
                                     current_input=utterance))
