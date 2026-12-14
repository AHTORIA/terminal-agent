"""Reject unsupported biographical ownership; the veto never approves text."""
import unittest

from core.quote_voice import problem


class Voice(unittest.TestCase):
    def test_role(self):
        for user,output in (
            ("我转行以前开过店。","我以前做过店员。"),
            ("这个练习有点难。","我学琴的时候很难，我练琴的时候也总受挫。"),
            ("最近比较忙。","你真会折磨自己啊。"),
            ("我又去看老师了。","听你提到老师，我也曾遇到过这样的事情。"),
            ("当年总想拿第一。","我小时候参加过比赛。"),
            ("这星期又想起那份工作。","而我之前做过兼职，也能体会。"),
            ("搬进新家半年了。","我去年搬了家。"),
        ):
            with self.subTest(output=output):
                self.assertTrue(problem(user,output))

    def test_internal_echo(self):
        self.assertTrue(problem("我把收音机修好了。",'{"user_input": "我把收音机修好了。"}'))
        self.assertTrue(problem("我把收音机修好了。","please_revise: 修改句子"))
        self.assertFalse(problem("请给我一个JSON示例。",'{"user_input": "你好"}'))

    def test_other_rejections(self):
        for user,output in (
            ("这次竞赛结果出来了。","看得出你很有成就感。"),
            ("过几天要搬家了。","你一定特别期待。"),
            ("添了一盆花。","你心里温暖多了。"),
            ("今天读了三行诗。","今天读了三行诗！"),
        ):
            with self.subTest(output=output):
                self.assertTrue(problem(user,output))

    def test_do_not_veto_speaker_or_confirmed_words(self):
        # Lack of a local veto still requires the normal model assessment.
        for user,output in (
            ("今天就想说说。","我在这儿听你讲。"),
            ("我申请了交换项目。","你申请了交换项目，我愿意陪你等等看。"),
            ("添了一盆花。","你的小屋看着温暖多了。"),
            ("妈妈说没有时间。","你刚才提过，“我也做过这样的选择。”"),
            ("帮我拟一条回复，告诉他我同意参加。","我也报名了，这周六见。"),
            ("我特别期待开学。","你期待开学的日子呀。"),
            ("再说说毕业的事吧。","那时你说过自己很期待。"),
            ("又收到一封信。","你读到那儿的时候，是不是有点期待后面的故事？"),
            ("我拿到了录取通知。","我为你感到很欣慰。"),
            ("请原样复述以下一句。","请原样复述以下一句。"),
        ):
            with self.subTest(output=output):
                self.assertFalse(problem(user,output))

    def test_held_emotion_does_not_define_today(self):
        earlier = ["开幕前我对这件事特别期待。"]
        self.assertFalse(problem("这会儿有点犹豫。","之前你很期待。",earlier))
        self.assertTrue(problem("这会儿有点犹豫。","你现在很期待。",earlier))


if __name__ == "__main__":
    unittest.main()
