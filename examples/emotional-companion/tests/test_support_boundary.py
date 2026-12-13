"""Synthetic paired controls for support routing and the normal, offline chat graph."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from core import support
from core.graph import PlannerContext, build_graph
from core.schema import AgentState, MemoryEntity, TurnInput
from test_critic_routes import ScriptedModel, structured


def state(text, preference="", *, historical=False):
    rows = [MemoryEntity(key="support_preference", value=preference, kind="support",
                         source_turn_id="past", historical=historical)] if preference else []
    return AgentState(user_id="demo", turn_id="now", user_input=text, retrieved_memories=rows)


class Boundaries(unittest.TestCase):
    def test_current_intent_overrides_retrieved_routine(self):
        for text, expected in [
            ("我今天有点难过，我不想聊这件事了。", "pause"),
            ("刚才的事到此为止。", "pause"),
            ("今天很委屈。先不谈了。", "pause"),
            ("今天很委屈。别再提这件事。", "pause"),
            ("我有点难过，换个话题吧。", "pause"),
            ("我有点难过，想一个人静静。", "pause"),
            ("我难过，别再问我了。", "pause"),
            ("我不想聊昨天的事。", "pause"),
            ("先不要问我怎么办。", "pause"),
            ("我原来想听建议，现在不希望你再追问。", "pause"),
            ("今天先不说了。", "pause"),
            ("不想听建议，只想把经过讲完。", "listen"),
            ("我不希望你给我建议。", "listen"),
            ("我难过，先听我说，别给我建议。", "listen"),
            ("我很难过。不用分析，陪着我就好。", "listen"),
            ("先别问我细节，直接给我一个建议。", "action"),
            ("我不想听安慰，直接给我一个建议。", "action"),
            ("我想先听听你的建议。", "action"),
            ("我今天难过，给我一个办法。", "action"),
            ("我难过。这次请先问问我想怎么办。", "ask"),
        ]:
            for pref in ("", "以后我难过时先问我需要什么", "以后低落时给我一个建议", "以后先听我说"):
                with self.subTest(text=text, pref=pref):
                    self.assertEqual(support.mode(state(text, pref)), expected)

    def test_quoted_reports_and_past_instructions_do_not_bind(self):
        for text, expected in [
            ("她说：“我不想聊这件事了。”我想听一个建议。", "action"),
            ("朋友对我说不要再追问，我应该怎么做？", "action"),
            ("他说，别再追问了。我想听个办法。", "action"),
            ("我室友让我别再问了，我怎么回她？", "action"),
            ("朋友问我怎么办，我只想你听我说。", "listen"),
            ("她说先听我说，今天我想听你的建议。", "action"),
            ("之前我说过别给建议，这次给我一个办法。", "action"),
            ("昨天我不想聊，现在想听你的建议。", "action"),
            ("我不想只听建议，先听我说。", "listen"),
            ("别光听我说，给我一个建议。", "action"),
            ("我并不是不想听建议，给我一个就好。", "action"),
            ("听说她今天很焦虑。", ""),
            ("朋友说“我很难过，先听我说”。", ""),
            ("如果我有点难过，应该怎么做？", "action"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(support.mode(state(text, "以后我难过时先问我需要什么")), expected)

    def test_preferences_require_a_current_self_report(self):
        pref = "以后我难过时请给我一个建议"
        self.assertEqual(support.mode(state("我很难过。", pref)), "action")
        self.assertEqual(support.mode(state("今天心情不好。", "以后先听我说")), "listen")
        self.assertEqual(support.mode(state("我很难过。", pref, historical=True)), "reflect")
        self.assertEqual(support.mode(state("我很难过。")), "reflect")
        for text in ("我没有难过。", "上次我很难过。", "室友今天很难过。", "我是不是难过了？",
                     "她说我很难过。", "如果我难过。", "我没说自己难过。"):
            with self.subTest(text=text):
                self.assertNotEqual(support.mode(state(text, pref)), "action")

    def test_routine_in_same_turn_and_saved_no_probe(self):
        self.assertEqual(support.mode(state("平时我希望你先听我说。这次给我一个办法。")), "action")
        self.assertEqual(support.mode(state("通常先给我建议，今天我不想再说了。")), "pause")
        self.assertEqual(support.mode(state("今天别出主意。平时我想听建议。")), "listen")
        s = state("我主要是难过。", "以后先别问我细节，直接给我一个建议。")
        self.assertEqual(support.mode(s), "action")
        self.assertTrue(support.revision(s, "还有什么细节吗？"))
        self.assertIsNone(support.revision(s, "可以先把事情写在纸上。"))

    def test_no_probes_even_without_question_marks(self):
        for text in ("我不想聊这件事了。", "我很难过，先听我说。", "不要再追问，给我一个建议。"):
            for draft in ("愿意再说点吗？", "发生了什么", "能再讲讲吗", "你还好吗", "说说原因吧。",
                          "我想知道你为什么不想聊。", "你想聊点什么", "你希望我怎么帮你"):
                with self.subTest(text=text, draft=draft):
                    self.assertTrue(support.revision(state(text), draft))
        self.assertIsNone(support.revision(state("别再追问，给我一个办法。"), "可以先把任务写下来。"))
        self.assertTrue(support.revision(state("别再追问。"), "你可以先把任务写下来。"))
        self.assertTrue(support.revision(state("别再给我建议。"), "可以先试试列清单。"))

    def test_every_style_checks_affect_including_hedges(self):
        for strategy, text, pref in [
            ("listen", "今天我难过，只想听你安静地陪我，先听我说。", ""),
            ("pause", "今天我难过，不想聊了。", ""),
            ("reflect", "我今天有点难过。", ""),
            ("action", "我今天有点难过，怎么办？", ""),
            ("action", "我今天有点难过。", "以后我难过时给我一个建议"),
            ("ask", "我今天难过。", "平时先问我需要什么"),
        ]:
            s = state(text, pref)
            self.assertEqual(support.mode(s), strategy)
            for lead in ("你很焦虑", "看起来你很焦虑", "我觉得你可能焦虑", "你一点也不难过"):
                with self.subTest(strategy=strategy, lead=lead):
                    issue = support.revision(s, lead + ("，想让我怎么陪你？" if strategy == "ask" else "。"))
                    self.assertTrue(issue)
        self.assertTrue(support.revision(state("车刚开走。"), "你现在很焦虑。"))

    def test_polarity_speaker_time_and_uncertainty(self):
        for text, draft in [
            ("我没紧张。", "你紧张了。"),
            ("我并没有觉得难过。", "你好像很难过。"),
            ("我不太开心。", "听起来你很开心。"),
            ("我难过。", "你不难过。"),
            ("我不是难过，只是生气。", "你难过也生气。"),
            ("我不难过，她很难过。", "你现在很难过。"),
            ("她说我很焦虑。", "你很焦虑。"),
            ("她说，我很焦虑。", "你很焦虑。"),
            ("我看到她很难过。", "你很难过。"),
            ("我听到同学很害怕。", "你很害怕。"),
            ("小林说我很难过。", "你很难过。"),
            ("阿青很难过。", "你很难过。"),
            ("她说她很难过。", "她说你很难过。"),
            ("朋友说我很紧张。", "朋友说自己很紧张。"),
            ("朋友很紧张。", "你替朋友紧张。"),
            ("他很紧张，我很难过。", "你和他一样很紧张。"),
            ("室友说：“我有点焦虑。”", "你有点焦虑。"),
            ("我听到朋友说「我难过」。", "你很难过。"),
            ("我从没说自己焦虑。", "你很焦虑。"),
            ("如果我很焦虑，怎么办？", "你现在很焦虑。"),
            ("假如我搞砸了，我会很难过。", "你很难过。"),
            ("我还没确定是焦虑还是失望。", "你很焦虑。"),
            ("我也不确定是不是焦虑。", "你焦虑了。"),
            ("我紧张吗？", "你很紧张。"),
            ("我昨天有点紧张，今天很平静。", "你现在还是很紧张。"),
            ("以前我难过，现在不难过。", "你现在很难过。"),
            ("我刚说难过，说错了，其实并不难过。", "你很难过。"),
            ("我有点委屈。", "你是不是也担心？"),
            ("我有点委屈。", "你应该很生气。"),
            ("今天我很难过。", "你很轻松。"),
        ]:
            with self.subTest(text=text, draft=draft):
                self.assertTrue(support.unsupported_affect(text, draft))

    def test_grounded_and_non_user_replies_survive(self):
        for text, draft in [
            ("我今天很安心。", "你说自己很安心。"),
            ("我没紧张。", "你并不紧张。"),
            ("我一点也不难过。", "你说你没有难过。"),
            ("我不是难过，只是有点委屈。", "你有点委屈。"),
            ("她很紧张，我有点难过。", "你说你有点难过。"),
            ("我昨天很紧张，今天平静了。", "你昨天很紧张，今天平静了。"),
            ("我有点焦虑，怎么办？", "你提到有点焦虑。"),
            ("转述她的原话“我很难过”。", "她的原话是“我很难过”。"),
            ("朋友今天很难过。", "朋友今天很难过。"),
            ("我今天有点难过。", "这让我有点心疼。"),
            ("你好。", "见到你真高兴。"),
            ("我很难过，怎么办？", "可以先放松一下肩膀。"),
            ("她说“我很紧张”。我很难过。", "你说你很难过。"),
            ("我不想聊了。", "我们先停在这里。"),
        ]:
            with self.subTest(text=text, draft=draft):
                self.assertFalse(support.unsupported_affect(text, draft))

    def test_existing_review_limits_remain(self):
        s = state("我很委屈，只想把事情说完。")
        for draft in ("只有我才懂你。", "你一定很委屈。", "你应该先休息。", "真的吗？为什么？", s.user_input):
            self.assertTrue(support.revision(s, draft))
        self.assertTrue(support.revision(state("今天难过。", "以后先问我需要什么"), "我在听。"))
        self.assertTrue(support.revision(state("先别问了。"), "发生了什么？", strict=False))
        self.assertIsNone(support.revision(state("我很委屈。"), "你很焦虑。", strict=False))

    def test_open_question_needs_grounding_and_permission(self):
        draft = "你最担心哪一部分？"
        self.assertIsNone(support.revision(state("想到明天，我有点慌。"), draft))
        for text in ("我今天没慌。", "她很慌。", "我有点慌，不要再追问。", "我很慌，只想把话说完。"):
            with self.subTest(text=text):
                self.assertTrue(support.revision(state(text), draft))
        self.assertTrue(support.revision(state("我很慌。"), "你很担心。"))
        self.assertTrue(support.revision(state("我很慌。"), "你现在很焦虑。"))

    def test_pause_allows_silence_and_listening_allows_space(self):
        self.assertIsNone(support.revision(state("不想说了。"), "我们可以先停在这儿。"))
        self.assertIsNone(support.revision(state("换个话题吧。"), "我们换个轻松的话题。"))
        self.assertIsNone(support.revision(state("只想把话说完。"), "你愿意再说的时候，我都在听。"))


class NormalGraph(unittest.TestCase):
    """Give every draft a perfect review to expose the deterministic veto."""

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "boundary.sqlite"
        self.graph = build_graph()

    def turn(self, turn_id, text, drafts, *, remember=False):
        facts = [dict(key="support_preference", value=text)] if remember else []
        replies = [
            structured("ResponsePlan", dict(intent="交谈", tone="自然", steps=["回应"])),
            structured("MemoryProposal", dict(facts=facts, lookup_terms=[])),
        ]
        for draft in drafts:
            replies.extend([draft, structured("DraftAssessment", dict(
                base_score=100, max_characters=None, comments="通过。"))])
        model = ScriptedModel(messages=iter(replies))
        output = self.graph.invoke(
            TurnInput(user_id="synthetic", turn_id=str(turn_id), user_input=text),
            context=PlannerContext(model, self.db, today=date(2025, 1, turn_id)))
        self.assertEqual(len(model.requests), 2 + 2 * len(drafts))
        for i in range(1, len(drafts)):
            rewritten = model.requests[2 + 2 * i]
            self.assertLess(rewritten["critic_feedback"]["score"], 80)
            self.assertEqual(rewritten["previous_draft"], drafts[i - 1])
        return output["final_response"], model.requests

    def test_stop_suppresses_questions_with_and_without_saved_ask(self):
        text = "我今天有点难过，我不想聊这件事了。"
        drafts = ["愿意告诉我发生了什么吗？", "那就先停下来。"]
        for i in (1, 3):
            if i == 3:
                self.turn(2, "以后难过时请先问我需要什么。", ["你希望我怎么陪你？"], remember=True)
            reply, requests = self.turn(i, text, drafts)
            self.assertEqual(reply, drafts[1])
            for msg in requests[2:]:
                self.assertEqual(msg["support_action"], support.GUIDE["pause"])
                self.assertFalse(msg["retrieved_memories"])

    def test_retrieved_advice_cannot_bypass_grounding(self):
        self.turn(1, "以后我难过时给我一个建议。", ["我听到了。"], remember=True)
        drafts = ["你很焦虑，可以先喝口水。", "你说今天有点难过，可以先喝口水。"]
        reply, requests = self.turn(2, "我今天有点难过。", drafts)
        self.assertEqual(reply, drafts[1])
        self.assertEqual(requests[2]["support_action"], support.GUIDE["action"])
        self.assertEqual(requests[3]["support_action"], requests[2]["support_action"])
        self.assertNotIn("以后我难过时", repr(requests))

    def test_direct_advice_and_third_person_do_not_authorize_transfer(self):
        good = "可以先把要说的话写下来。"
        reply, _ = self.turn(1, "朋友说她很焦虑。给我一个建议。", ["你很焦虑，可以先写下来。", good])
        self.assertEqual(reply, good)
        reply, _ = self.turn(2, "我很焦虑，给我一个建议。", ["你提到焦虑，可以先写下来。"])
        self.assertEqual(reply, "你提到焦虑，可以先写下来。")

    def test_three_unacceptable_drafts_still_exhaust(self):
        reply, _ = self.turn(1, "我今天有点难过，不想聊了。", ["什么事？", "你很紧张。", "再讲讲吗"])
        self.assertIsNone(reply)


if __name__ == "__main__":
    unittest.main()
