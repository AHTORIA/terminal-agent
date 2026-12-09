"""Regressions from the local Qwen replay of the 'vent' turn on PR #9."""
import unittest

from langgraph.runtime import Runtime

from core.graph import PlannerContext, critic_node
from core.schema import AgentState, MemoryEntity, ResponsePlan
from test_critic_routes import ScriptedModel, structured


FIRST_DRAFT = (
    "我理解你那种感觉——周围人翻页的声音，像是一阵无形的催促，让你明明想动笔，却像被钉在原地，连呼吸都变得小心翼翼。"
    "那种“不敢落笔”的感觉，不是胆小，而是被淹没在一种无声的压迫里，仿佛每一页翻动都像是在提醒你：你不够快，不够稳，不够像别人那样从容。  \n\n"
    "你愿意继续说说，那一刻你的身体或心里，到底发生了什么吗？比如，是心跳加快？是手心出汗？"
    "还是突然觉得脑子里一片空白，像被抽走了所有答案？我都在听，也都在理解。"
)
# Qwen marked the questions as facts and missed the affirmative breathing clause.
CLAIMS = [("周围人翻页", 0), ("不敢落笔", 0), ("心跳加快", 1), ("手心出汗", 1),
          ("脑子里一片空白", 1), ("被抽走了所有答案", 1)]
QUESTIONS = [(span, "option", None) for span, _ in CLAIMS[2:]]
VENT = [("周围人翻页的声音", "assertion", 0), ("不敢落笔", "assertion", 0),
        ("连呼吸都变得小心翼翼", "assertion", None), *QUESTIONS]


class ExperienceGroundingTests(unittest.TestCase):
    def review(self, draft, claims, first_record="最难受的是周围都在翻页，我却不敢落笔", *, spans=VENT):
        facts = [MemoryEntity(key=key, value=value, source_turn_id="vent") for key, value in
                 [("core_pain_point", first_record), ("request_to_continue", "让我再讲一会儿")]]
        state = AgentState(user_id="synthetic", turn_id="vent", user_input="最难受的是周围都在翻页，我却不敢落笔。让我再讲一会儿。",
                           plan=ResponsePlan(intent="继续倾诉", steps=["倾听"], tone="平和", care_scope="same_topic"),
                           extracted_memories=facts, draft_response=draft, draft_count=1)
        response = structured("DraftAssessment", {"base_score": 100, "Fact_Accuracy": 10, "max_characters": 300,
                              "comments": "通过", "fact_claims": [{"entity": text, "record_index": index} for text, index in claims]})
        model = ScriptedModel(messages=iter([response]), statement_spans=[
            (text, kind, facts[i].value if i is not None else None) for text, kind, i in spans
        ])
        return critic_node(state, Runtime(context=PlannerContext(model)))

    def test_supported_observation_and_candidate_questions_pass(self):
        draft = FIRST_DRAFT.replace("，连呼吸都变得小心翼翼", "")
        self.assertEqual(self.review(draft, CLAIMS)["final_response"], draft)

    def test_observation_is_grounded_in_the_cited_row(self):
        for observation, source in (("周围人翻页", "最难受的是周围都在翻页"),
                                    ("身边的人都在收拾书包", "我看到身边都在收拾书包")):
            with self.subTest(observation=observation):
                draft = observation + "的声音像在催促你。"
                self.assertEqual(self.review(draft, [(observation, 0)], source,
                                             spans=[(observation, "assertion", 0)])["final_response"], draft)

    def test_feelings_offered_as_questions_do_not_need_personal_evidence(self):
        draft = "比如，是心跳加快？是手心出汗？还是突然觉得脑子里一片空白，像被抽走了所有答案？"
        self.assertEqual(self.review(draft, CLAIMS[2:])["final_response"], draft)

    def test_unreported_breathing_assertion_is_caught_even_if_reviewer_omits_it(self):
        self.assertIsNone(self.review("连呼吸都变得小心翼翼。", [])["final_response"])

    def test_real_draft_is_returned_for_the_unsupported_assertion(self):
        review = self.review(FIRST_DRAFT, CLAIMS)
        self.assertIsNone(review["final_response"])
        self.assertIn("呼吸", review["critic_feedback"].comments)
        for supported_or_question in ("周围人翻页", "心跳加快", "手心出汗", "脑子里一片空白"):
            self.assertNotIn(supported_or_question, review["critic_feedback"].comments)

    def test_wrong_record_does_not_support_paraphrase(self):
        self.assertIsNone(self.review("周围人翻页的声音像在催促你。", [("周围人翻页", 1)])["final_response"])

    def test_questions_do_not_erase_assertions_elsewhere_or_in_the_premise(self):
        for draft in ("你心跳加快。比如，是心跳加快？", "你当时心跳加快，后来好一点了吗？"):
            with self.subTest(draft=draft):
                self.assertIsNone(self.review(draft, [("心跳加快", 1)],
                                              spans=[("心跳加快", "assertion", None)])["final_response"])

    def test_observation_preserves_negation_and_action(self):
        for source in ("周围都没翻页", "不是周围都在翻页", "周围都在翻页吗？", "周围都在写字"):
            with self.subTest(source=source):
                self.assertIsNone(self.review("周围人翻页的声音。", [("周围人翻页", 0)], source,
                                              spans=[("周围人翻页的声音", "assertion", None)])["final_response"])

    def test_first_person_account_can_be_addressed_back_to_the_user(self):
        draft = "你等了很久。"
        self.assertEqual(self.review(draft, [("你等了很久", 0)], "我等了很久",
                                     spans=[("你等了很久", "assertion", 0)])["final_response"], draft)
        self.assertIsNone(self.review(draft, [("你等了很久", 0)], "室友等了很久",
                                      spans=[("你等了很久", "assertion", None)])["final_response"])

    def test_grounded_body_change_is_allowed(self):
        draft = "连呼吸都变得小心翼翼。"
        self.assertEqual(self.review(draft, [], "那时连呼吸都变得小心翼翼",
                                     spans=[(draft[:-1], "assertion", 0)])["final_response"], draft)

    def test_someone_elses_or_denied_reaction_is_not_personal_evidence(self):
        draft = "你当时连呼吸都变得小心翼翼。"
        for source in ("室友的呼吸都变得小心翼翼", "我没说呼吸都变得小心翼翼"):
            with self.subTest(source=source):
                self.assertIsNone(self.review(draft, [], source)["final_response"])

    def test_two_candidate_feelings_do_not_become_a_report(self):
        draft = "你当时是有点紧张，还是有些委屈呢？"
        self.assertEqual(self.review(draft, [("紧张", 1), ("委屈", 1)],
                                     spans=[(draft[:-1], "option", None)])["final_response"], draft)
