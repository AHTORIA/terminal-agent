"""A question licenses a name answer. It cannot turn a refusal into a name."""
import unittest
from core.schema import ChatMessage
import test_name_withdrawal as cases


class AnswerScope(unittest.TestCase):
    setUp = cases.NameWithdrawalTests.setUp
    turn = cases.NameWithdrawalTests.turn
    current = cases.NameWithdrawalTests.current

    def check_answer(self, question, text, proposed, allowed=False):
        self.turn("answer", text, proposed, history=(ChatMessage(role="assistant", content=question),))
        self.assertEqual(self.current(), (proposed, "answer") if allowed else ("青柚七号", "setup"))

    def test_decline_and_response_particles_are_not_replacements(self):
        for i, value in enumerate(("收到", "好的", "谢谢", "我现在不想说", "别问了", "先不要叫我", "暂时不告诉你",
                                   "不用了", "不想说", "对不起", "不太愿意讲", "No thanks", "OK", "随便吧")):
            with self.subTest(value=value):
                self.turn(f"decline-{i}", value+"。", value,
                          history=(ChatMessage(role="assistant", content="你希望我怎么称呼你？"),))
                self.assertEqual(self.current(), ("青柚七号", "setup"))

    def test_a_reference_to_the_existing_form_is_not_a_new_form(self):
        for i, value in enumerate(("还是原来那个吧", "用以前的就好", "照旧", "就按之前的称呼", "不用改了", "暂时不方便透露")):
            with self.subTest(value=value):
                self.turn(f"same-{i}", value+"。", value,
                          history=(ChatMessage(role="assistant", content="你希望我怎么称呼你？"),))
                self.assertEqual(self.current(), ("青柚七号", "setup"))

    def test_does_not_use_a_third_party_s_question_or_command(self):
        self.check_answer("他接着问，我该怎么称呼你？", "远帆。", "远帆")
        self.turn("order", "我叫你早点睡。", "你早点睡")
        self.assertEqual(self.current(), ("青柚七号", "setup"))
        self.turn("order2", "我叫她带一把伞。", "她带一把伞")
        self.assertEqual(self.current(), ("青柚七号", "setup"))

    def test_not_a_single_unambiguous_answer(self):
        self.check_answer("我该怎么称呼你？", "星河。算了，不要叫这个。", "星河")

    def test_a_declared_ambiguous_name_is_still_a_name(self):
        self.check_answer("我该怎么称呼你？", "请叫我收到。", "收到", True)

    def test_name_after_a_direct_question(self):
        for i, value in enumerate(("初见", "O'Neill", "林 一", "不二", "别夏", "Lumi", "明天", "知了", "曼·英")):
            with self.subTest(value=value):
                key=f"valid-{i}"
                self.turn(key, value+"。", value, history=(ChatMessage(role="assistant", content="欢迎回来。我该怎么称呼你？"),))
                self.assertEqual(self.current(), (value, key))
