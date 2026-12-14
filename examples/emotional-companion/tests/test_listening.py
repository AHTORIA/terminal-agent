"""Development regressions using synthetic turns and a deliberately fallible writer."""
from __future__ import annotations

from datetime import date
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from langchain_core.messages import AIMessage

from core import episode_book
from core.graph import PlannerContext, build_graph
from core.schema import ChatMessage, DataConflict, TurnInput


class Offline:
    """Emit the same draft indefinitely. Scores are test inputs, never observations."""

    def __init__(self, draft, *, score=87, limit=None):
        self.draft = draft
        self.score = score
        self.limit = limit
        self.writes = []
        self.reviews = []

    def invoke(self, messages):
        self.writes.append(json.loads(messages[-1].content))
        return AIMessage(content=self.draft)

    def with_structured_output(self, schema):
        def invoke(messages):
            data = json.loads(messages[-1].content)
            if schema.__name__ == "ResponsePlan":
                return dict(intent="交谈", tone="随和", steps=["回应"], care_scope="skip")
            if schema.__name__ == "MemoryProposal":
                return dict(facts=[], lookup_terms=[])
            if schema.__name__ == "DraftAssessment":
                self.reviews.append(data)
                return dict(base_score=self.score, Fact_Accuracy=10, max_characters=self.limit,
                            fact_claims=[], comments="合成测试给定的审查意见。")
            raise AssertionError(schema.__name__)

        return SimpleNamespace(invoke=invoke)


class Listening(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.graph = build_graph()

    def run_turn(self, text, draft, *, book=False, old="", **review):
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "test.sqlite"
            model = Offline(draft, **review)
            policy = None
            if book:
                episode_book.enroll(db, "local", revision="", consent=True)
                policy = episode_book.Policy(arm="full")
                if old:
                    self.graph.invoke(TurnInput(user_id="local", turn_id="old", user_input=old),
                                      context=PlannerContext(Offline("我听到了。"), db,
                                                             today=date(2025, 2, 1), book=policy))
            history = [ChatMessage(role="user", content=old)] if old else []
            events = list(self.graph.stream(
                TurnInput(user_id="local", turn_id="now", user_input=text, chat_history=history),
                context=PlannerContext(model, db, today=date(2025, 2, 2), book=policy),
                stream_mode="updates"))
        return events[-1]["critic"], model, events

    def test_unsupported_drafts_cannot_win_with_a_lenient_reviewer(self):
        for text, draft, feeling in [
            ("乐谱寄给出版社了。我有点紧张，只想有人听我说。", "编辑已经在校对乐谱了，你有点紧张。", "紧张"),
            ("我把报告递上去了。我有点不安，先听我说。", "那份报告现在在会上讨论了，你有点不安。", "不安"),
            ("我的合唱排练取消了。我很失落，先听我说。", "你失落是因为你怕自己没进步。", "失落"),
            ("我的申请交了。现在有点担心，只想你听我说。", "你其实是想证明自己，才会担心。", "担心"),
            ("我刚做的样衣送去改了。我有点委屈，只想说说。", "你做的是什么", "委屈"),
            ("我交了设计稿。现在心里有点慌，先听我说。", "你交了设计稿。现在心里有点慌，先听你说。", "慌"),
            ("我把照片寄回去了。我很难过，先听我说。", "你刚才还说过你要搬到湖滨大厦。", "难过"),
        ]:
            with self.subTest(draft=draft):
                result, model, events = self.run_turn(text, draft)
                self.assertNotEqual(result["final_response"], draft)
                self.assertIn(feeling, result["final_response"] or "")
                self.assertFalse(events[4]["critic"]["critic_feedback"].approved)
                self.assertEqual(result["critic_feedback"].score, 87)
                self.assertEqual(model.reviews[-1]["draft_response"], result["final_response"])

    def test_repeated_questions_have_a_reviewed_last_candidate(self):
        for book in (False, True):
            with self.subTest(book=book):
                rejected = "你画的是什么？"
                result, model, events = self.run_turn(
                    "我画了一张街景，今天很开心。只想你听我说。", rejected, book=book)
                self.assertIn("开心", result["final_response"] or "")
                self.assertEqual(len(model.writes), 1)
                self.assertEqual(len(model.reviews), 1)
                self.assertNotIn(rejected, repr(model.reviews))
                self.assertEqual(events[4]["critic"]["critic_feedback"].local_check, "倾听要求未通过")
                self.assertEqual(model.reviews[-1]["draft_response"], result["final_response"])
                self.assertEqual(events[-2]["executor"]["draft_count"], 2)

    def test_archive_does_not_supply_unrelated_context(self):
        old = "我的工作室在榕溪路。"
        for book in (False, True):
            with self.subTest(book=book):
                answer = "嗯，我在听。"
                result, model, events = self.run_turn("只想你听我说。", answer, book=book, old=old)
                self.assertEqual(result["final_response"], answer)
                self.assertNotIn("榕溪路", repr(model.writes + model.reviews))
                self.assertNotIn("榕溪路", repr(events[1]["memory"]["retrieved_memories"]))

    def test_a_good_first_draft_stays_intact(self):
        answer = "嗯，有点紧张啊。我在这儿听着。"
        result, model, _ = self.run_turn("稿子寄出去了。我有点紧张，先听我说。", answer)
        self.assertEqual(result["final_response"], answer)
        self.assertEqual(len(model.writes), 1)
        self.assertEqual(result["critic_feedback"].score, 87)

    def test_declined_or_overlong_last_candidate_never_ships(self):
        for review in ({"score": 56}, {"limit": 2}):
            with self.subTest(review=review):
                result, model, _ = self.run_turn("我今天很难过。先听我说。", "你怎么了？", **review)
                self.assertIsNone(result["final_response"])
                self.assertFalse(result["critic_feedback"].approved)
                self.assertEqual(len(model.reviews), 2)

    def test_unattributed_affect_is_not_repeated_as_the_users(self):
        for text in ("她说她很难过。先听我说。", "昨天我很难过，先听我说。",
                     "如果计划取消，我很难过。先听我说。", "女儿打来电话，很难过。先听我说。",
                     "我并没有很难过。先听我说。", "我不知道是不是难过。先听我说。",
                     "他写了“我很难过”。我要继续讲，听我说。"):
            with self.subTest(text=text):
                result, model, _ = self.run_turn(text, "你做的是什么")
                self.assertIn("听", result["final_response"] or "")
                self.assertNotIn("难过", result["final_response"])
                self.assertEqual(len(model.writes), 2)

    def test_no_claim_about_the_next_step_without_a_feeling(self):
        result, _, _ = self.run_turn("昨晚投出稿件了，先听我说。", "编辑正在看了。")
        self.assertIn("听", result["final_response"] or "")
        self.assertNotIn("编辑", result["final_response"])

    def test_an_actual_listening_reply_is_not_a_question(self):
        for answer in ("嗯，你有点紧张。我在听呢。", "有点紧张啊，我认真听着。"):
            with self.subTest(answer=answer):
                result, model, _ = self.run_turn("我有点紧张。先听我说。", answer)
                self.assertEqual(result["final_response"], answer)
                self.assertEqual(len(model.writes), 1)

    def test_no_takeover_of_other_intents(self):
        for text in ("我想先听听你的看法。", "他有点委屈，我先听他说。", "请先听我说然后给我一个建议。",
                     "你先听我说再告诉我应该怎么办？", "先听我说，我刚才说错了。", "先听我说，帮我写句话。",
                     "听我说，你还记得我刚才提到的是什么吗？", "我想先听你讲个故事。",
                     "朋友对我说“先听我说”。", "以后难过时请先听我说。", "我今天不想说了。",
                     "我紧张。", "……", "我现在不想让你只听我说。", "我想听听我录下来的音乐。"):
            with self.subTest(text=text):
                result, model, _ = self.run_turn(text, "好。")
                for payload in model.writes:
                    self.assertNotIn("reply_task", payload)
                self.assertNotIn("我在这儿听着", result["final_response"] or "")

    def test_literal_reply_is_still_exact(self):
        answer = "好"
        result, model, _ = self.run_turn("我很紧张，先听我说，只回「好」。", answer)
        self.assertEqual(result["final_response"], answer)
        self.assertEqual(model.writes[0]["required_reply"], answer)
        self.assertNotIn("reply_task", model.writes[0])

    def test_default_archive_scope_does_not_delete_the_older_quote(self):
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "book.sqlite"
            episode_book.enroll(db, "local", revision="", consent=True)
            old = "我的工作室在榕溪路。"
            def turn(tid, text, answer):
                model = Offline(answer)
                self.graph.invoke(TurnInput(user_id="local", turn_id=tid, user_input=text),
                                  context=PlannerContext(model, db, today=date(2025, 5, 1),
                                                         book=episode_book.Policy()))
                return repr(model.writes + model.reviews)

            turn("a", old, "嗯。")
            quiet = turn("b", "我把工作室的设计稿交了，有点紧张，先听我说。", "嗯，有点紧张啊。我在听。")
            self.assertNotIn("榕溪路", quiet)
            self.assertIn("榕溪路", turn("c", "我又在工作室待了一天。", "嗯。"))

    def test_per_turn_consent_still_required(self):
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "book.sqlite"
            episode_book.enroll(db, "local", revision="", consent=True, per_turn=True)
            model = Offline("我在听。")
            with self.assertRaises(DataConflict):
                self.graph.invoke(TurnInput(user_id="local", turn_id="now", user_input="我紧张，先听我说。"),
                                  context=PlannerContext(model, db, today=date(2025, 5, 1),
                                                         book=episode_book.Policy()))
            self.assertFalse(model.writes or model.reviews)


if __name__ == "__main__":
    unittest.main()
