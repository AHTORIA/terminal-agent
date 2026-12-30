"""Presentation punctuation must not change the content of a citation."""
import unittest

from core.grounding import FactClaim, check_claims
from core.schema import MemoryEntity


class TitleEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.rows = [MemoryEntity(key="work", value=value, source_turn_id="t")
                     for value in ("星光剧场", "星光剧场续集")]

    def check(self, draft="你提到《星光剧场》。", source="星光剧场", entity="《星光剧场》", index=0):
        return check_claims([FactClaim(entity=entity, record_index=index)], draft,
                            self.rows, set(), wording_source=source)

    def test_only_added_punctuation(self):
        self.assertEqual(self.check(), [])
        self.assertEqual(self.check(entity="星光剧场"), [])
        self.assertEqual(self.check(source="《星光剧场》"), [])

    def test_requires_exact_utterance_value_and_right_index(self):
        for source in ("", "我没看星光剧场", "星光剧场续集"):
            self.assertTrue(self.check(source=source))
        for index in (None, -1, 1, 2):
            self.assertTrue(self.check(index=index))
        self.assertTrue(self.check(draft="你提到《星光》。", source="星光", entity="《星光》"))
        self.assertTrue(self.check(draft="你提到《星光剧场2》。", entity="《星光剧场2》"))

    def test_other_claims_and_tools_are_still_checked(self):
        for added in ("《陌生作品》", "08:30", "我已为你播放。", "我已经设置提醒。"):
            self.assertTrue(self.check(draft="《星光剧场》。" + added))

    def test_literal_echo_need_not_be_saved_but_assertions_still_need_a_record(self):
        question = "想聊聊《星光剧场》里的哪一段？"
        for source in ("星光剧场", "《星光剧场》"):
            self.assertEqual(check_claims([], question, [], set(), wording_source=source), [])
            for extra in ("《星光剧场续集》", "08:30", "已经播放了。", "我已设置提醒。"):
                self.assertTrue(check_claims([], question + extra, [], set(), wording_source=source))
            for index in (None, -1, 0):
                claim = FactClaim(entity="《星光剧场》", record_index=index)
                self.assertTrue(check_claims([claim], question, [], set(), wording_source=source))
        for other in ("", "星光", "不想聊星光剧场", "星光剧场续集", "《星光剧场》和别的片子"):
            self.assertTrue(check_claims([], question, [], set(), wording_source=other))
        self.assertTrue(check_claims([], "我们约在08:30。", [], set(), wording_source="08:30"))

    def test_current_only_can_echo_the_title_without_reading_or_writing(self):
        from unittest.mock import patch

        from core.graph import PlannerContext, build_graph
        from core.schema import TurnInput
        from test_critic_routes import ScriptedModel, structured

        question = "《星光剧场》里，哪一幕让你最难忘？"
        plan = structured("ResponsePlan", dict(intent="交流", tone="自然", steps=["回应"]))
        review = structured("DraftAssessment", dict(base_score=96, max_characters=None, comments="询问用户感受"))
        model = ScriptedModel(messages=iter([plan] + [question, review] * 3))
        turn = TurnInput(user_id="a", turn_id="one", user_input="星光剧场")
        with patch("sqlite3.connect", side_effect=AssertionError("storage accessed")):
            result = build_graph().invoke(turn, context=PlannerContext(model, current_only=True))
        self.assertEqual(result["final_response"], question)
        self.assertEqual(len(model.requests), 3)
        self.assertEqual(model.requests[-1]["evidence"], [])
