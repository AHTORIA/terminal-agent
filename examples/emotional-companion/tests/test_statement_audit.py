"""PR #10 statement cases with fixed semantic readings, no model service."""
import json
import unittest
from unittest.mock import Mock

from langgraph.runtime import Runtime

from core.graph import PlannerContext, critic_node
from core.grounding import FactClaim, check_claims as original_checks
from core.schema import AgentState, CareTask, MemoryEntity, ResponsePlan
from core.statement_audit import MAX_AUDIT_READS, check_claims


def scripted(*responses):
    model = Mock()
    model.with_structured_output.return_value.invoke.side_effect = responses
    return model


def rows(*values):
    return [MemoryEntity(key=f"note{i}", value=value, source_turn_id=f"row{i}")
            for i, value in enumerate(values)]


def supported(quote):
    return {"evidence": quote, "verdict": "有据", "problem": ""}


def unsupported(span, reason="无据"):
    return {"evidence": "", "verdict": reason, "problem": span}


FACT = {"kinds": ["事实"]}


class StatementAuditTests(unittest.TestCase):
    def test_critic_default_and_opt_in_with_the_same_omission(self):
        draft = "你喉咙发紧，后来缓过来了吗？"
        state = AgentState(
            user_id="synthetic", turn_id="opt-in", user_input="我在台下听完了发言。",
            plan=ResponsePlan(intent="倾诉", tone="平和", steps=["倾听"], care_scope="same_topic"),
            draft_count=1, draft_response=draft,
        )
        initial_grade = {"Fact_Accuracy": 10, "fact_claims": [], "base_score": 100,
                         "comments": "初评通过", "max_characters": None}
        model = scripted(initial_grade)
        standard = critic_node(state, Runtime(context=PlannerContext(model)))
        self.assertEqual(standard["final_response"], draft)
        self.assertEqual(model.with_structured_output.call_count, 1)
        model = scripted(initial_grade, FACT, unsupported("喉咙发紧"))
        audited = critic_node(state, Runtime(context=PlannerContext(model, deep_audit=True)))
        self.assertIsNone(audited["final_response"])
        self.assertIn("喉咙发紧", audited["critic_feedback"].comments)
        self.assertEqual(model.with_structured_output.call_count, 3)

    def test_default_is_exact_checker(self):
        for index in [None, 0, -1, 10]:
            claims = [FactClaim(entity="门口", record_index=index)]
            args = (claims, "你在门口等了十分钟。", rows("我在门口等过。"), set())
            self.assertEqual(check_claims(*args, check_task=True), original_checks(*args))

    def test_missing_assertions_and_question_premises(self):
        memories = rows("我在台下听完了发言。", "散场后我才回家。")
        for draft, phrase, kinds in [
            ("你攥紧了拳头。那一刻，你最想说什么？", "你攥紧了拳头", ["事实", "开放问句"]),
            ("你喉咙发紧，后来缓过来了吗？", "你喉咙发紧", ["事实"]),
            ("你明明很委屈。要不要说说是哪一刻最难受？", "你明明很委屈", ["事实", "开放问句"]),
        ]:
            with self.subTest(draft=draft):
                model = scripted({"kinds": kinds}, unsupported(phrase))
                problems = check_claims([], draft, memories, set(), model)
                self.assertIn(phrase, problems[0])

    def test_whole_supported_paraphrases(self):
        for draft, row in [
            ("你的声音变得沙哑。", "我说着说着，嗓子就哑了。"),
            ("你在门口站了差不多十分钟。", "我在门口站了大约十分钟。"),
            ("等大家都走了，你才开口。", "大家都走了以后，我才说话。"),
            ("你把消息改了好几次，最后还是没发。", "那条消息我改了好几遍，到最后也没发出去。"),
        ]:
            with self.subTest(draft=draft):
                model = scripted(FACT, supported(row), supported(row))
                claim = FactClaim(entity=draft[:-1], record_index=0)
                self.assertEqual(check_claims([claim], draft, rows(row), set(), model), [])

    def test_offered_feelings_are_not_evidence_of_a_feeling(self):
        model = scripted({"kinds": ["开放问句", "其他"]})
        claims = [FactClaim(entity=span, record_index=None) for span in ["委屈", "失落"]]
        self.assertFalse(check_claims(claims, "是委屈还是失落？也可以都不选。", [], set(), model))
        self.assertEqual(model.with_structured_output.call_count, 1)

    def test_actor_and_polarity_are_kept_in_full_sentence(self):
        for sentence, quote, short, verdict in [
            ("是你先把窗帘拉上的。", "同桌先把窗帘拉上，又坐回了座位。", "先把窗帘拉上", "主体不符"),
            ("你急得直跺脚。", "我没有急得直跺脚。", "急得直跺脚", "极性不符"),
        ]:
            with self.subTest(sentence=sentence):
                model = scripted(FACT, unsupported(short, verdict))
                claim = FactClaim(entity=short, record_index=0)
                self.assertIn(verdict, check_claims([claim], sentence, rows(quote), set(), model)[0])
                call = model.with_structured_output.return_value.invoke.call_args
                payload = json.loads(call.args[0][-1].content)
                self.assertEqual(payload["助手原文"], sentence)
                self.assertEqual(payload["用户原话"], [quote])

    def test_entailment_receives_full_sentence_and_only_the_cited_row(self):
        sentence = "你把耳机放回了书包。"
        facts = rows("我把耳机放回了书包。", "室友也把耳机放回了书包。")
        # Even an affirmative verdict cannot use a quote from a withheld row.
        yes = supported(facts[0].value)
        model = scripted(FACT, yes, yes)
        problems = check_claims([FactClaim(entity="耳机", record_index=1)], sentence, facts, set(), model,
                                current_input=facts[0].value)
        reader = model.with_structured_output.return_value.invoke
        last = json.loads(reader.call_args.args[0][-1].content)
        self.assertEqual(last, {"用户原话": [facts[1].value], "助手原文": sentence, "核对片段": "耳机"})
        self.assertTrue(any("未引到原话" in p for p in problems))

    def test_standalone_task_and_an_inserted_personal_claim(self):
        answer = "曲线在区间上的面积给出该区间的概率。"
        invented = "你昨天在车站哭了。"
        opts = dict(current_input="帮我解释概率密度", check_task=True)
        model = scripted({"standalone": True})
        self.assertFalse(check_claims([], answer, [], set(), model, **opts))
        self.assertEqual(model.with_structured_output.call_count, 1)
        for scope in (False, "true"):
            model = scripted({"standalone": scope}, {"kinds": ["其他", "事实"]}, unsupported(invented))
            problems = check_claims([], answer + invented, [], set(), model, **opts)
            self.assertIn(invented[:-1], problems[0])

    def test_time_metadata_stays_bound_to_the_cited_row(self):
        facts = rows("后来我舒心多了。", "今天我非常担心。")
        facts[1].historical = True
        facts[1].recorded_on = "2026-01-07"
        facts[1].event_on = "2026-01-07"
        claim = FactClaim(entity="担心", record_index=1)
        model = scripted(FACT, supported(facts[1].value), supported(facts[1].value))
        self.assertFalse(check_claims([claim], "你当时很担心。", facts, set(), model, current_input="嗯"))
        calls = model.with_structured_output.return_value.invoke.call_args_list
        payload = json.loads(calls[-1].args[0][-1].content)
        self.assertEqual(payload["证据时态"], [
            {"陈述日期": "2026-01-07", "事件日期": "2026-01-07", "历史记录": True},
        ])
        self.assertEqual(payload["用户原话"], [facts[1].value])

    def test_current_utterance_is_evidence_but_not_a_memory_row(self):
        utterance = "想到明天的高数考试，我还是有点慌"
        sentence = "你对明天的高数考试感到紧张。"
        yes = supported(utterance)
        for index in (None, 0, -1):
            model = scripted(FACT, yes, yes)
            claim = FactClaim(entity="高数考试", record_index=index)
            problems = check_claims([claim], sentence, [], set(), model, current_input=utterance)
            self.assertEqual(bool(problems), index is not None)

    def test_verified_care_suffix_does_not_excuse_a_false_claim(self):
        facts = rows("我明天考高数")
        task = CareTask(key="note0", source_turn_id="row0", quote=facts[0].value, due_on="2026-03-02")
        suffix = f"你之前说过「{task.quote}」，现在感觉怎么样？"
        model = scripted()
        self.assertFalse(check_claims([], suffix, facts, set(), model, care_task=task))
        wrong = FactClaim(entity="高数", record_index=1)
        self.assertTrue(check_claims([wrong], suffix, facts, set(), model, care_task=task))
        model = scripted(FACT, unsupported("你哭了"))
        self.assertTrue(check_claims([], "你哭了。 " + suffix, facts, set(), model, care_task=task))

    def test_invalid_semantic_reading_cannot_approve(self):
        for invalid in ({"kinds": []}, {"unrelated": []}):
            self.assertTrue(check_claims([], "你喉咙发紧，后来缓过来了吗？", [], set(), scripted(invalid)))
        self.assertTrue(check_claims([], "你喉咙发紧。", [], set(), scripted(FACT, {"evidence": ""})))

    def test_unsupported_tool_and_anchor_do_not_use_the_model(self):
        model = scripted()
        for draft in ("已为你设置提醒。", "你之前说过《不存在》。"):
            self.assertTrue(check_claims([], draft, [], set(), model))
        model.with_structured_output.assert_not_called()

    def test_read_budget_fails_closed_on_excessive_draft(self):
        model = scripted(*[{"kinds": ["事实"] * 6}] * 4, *[supported("我等过")] * 24)
        problems = check_claims([], "你等过。" * 24, rows("我等过"), set(), model)
        self.assertIn("上限", problems[0])
        self.assertEqual(model.with_structured_output.call_count, MAX_AUDIT_READS)
