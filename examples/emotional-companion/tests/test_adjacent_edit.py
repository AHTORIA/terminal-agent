"""Synthetic regressions, including privacy boundaries and a simulated calendar."""
from contextlib import closing
from datetime import date
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage

from core import adjacent_edit as edit, episode_book, grounding, management, memory, timeline
from core.graph import PlannerContext, build_graph
from core.schema import AgentState, ChatMessage, DataConflict, TurnInput

FIRST = "今天把我做的蓝色陶瓷蜗牛送去烧了。现在有点紧张，只想有人听我说。"
FIX = "说错了，是绿色的。你还记得我做的是什么、什么颜色吗？"
ASK = "上次我做的陶瓷蜗牛是什么颜色来着？"
ANSWER = "你做的是绿色的陶瓷蜗牛。"
DAY = date(2025, 1, 17)
LATER = date(2025, 4, 17)


class Model:
    """The writer keeps asking a question. No inferred facts, no matching reader."""
    def __init__(self):
        self.seen = []

    def invoke(self, messages):
        self.seen.append(messages[-1].content)
        return AIMessage(content="烧的是什么呀？")

    def with_structured_output(self, schema):
        def invoke(messages):
            self.seen.append(messages[-1].content)
            if schema.__name__ == "ResponsePlan":
                return dict(intent="聊天", tone="随和", steps=["回应"], care_scope="skip")
            if schema.__name__ == "MemoryProposal":
                return dict(facts=[], lookup_terms=[])
            if schema.__name__ == "DraftAssessment":
                return dict(base_score=92, Fact_Accuracy=10, max_characters=None,
                            fact_claims=[], comments="合成审查。")
            if schema.__name__ == "RecallSelection":
                return dict(index=None, quote="")
            raise AssertionError(schema.__name__)
        return SimpleNamespace(invoke=invoke)


def history(text):
    return [ChatMessage(role="user", content=text), ChatMessage(role="assistant", content="嗯，我听着。")]


class EditCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = build_graph()

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.db = Path(folder.name) / "temporary.sqlite"
        self.model = Model()

    def turn(self, tid, text, *, previous="", prior=None, day=DAY, uid="public", **kw):
        values = list(self.graph.stream(TurnInput(user_id=uid, turn_id=tid, user_input=text,
            chat_history=history(previous) if previous else [], adjacent_turn_id=prior, **kw),
            context=PlannerContext(self.model, self.db, today=day)))
        return values[-1]["critic"], values[1]["memory"]

    def read(self, query, args=()):
        with closing(sqlite3.connect(self.db)) as db:
            return db.execute(query, args).fetchall()

    def repair(self):
        self.turn("one", FIRST)
        self.model.seen.clear()
        return self.turn("two", FIX, previous=FIRST, prior="one")

    def test_listener_corrects_and_reopens_without_the_chat_log(self):
        initial, _ = self.turn("one", FIRST)
        self.assertIn("有点紧张", initial["final_response"])
        self.assertNotIn("？", initial["final_response"])
        self.model.seen.clear()
        result, delta = self.turn("two", FIX, previous=FIRST, prior="one")
        self.assertEqual(result["final_response"], ANSWER)
        self.assertEqual(result["critic_feedback"].local_check, "更正记录")
        self.assertEqual(len(delta["extracted_memories"]), 1)
        self.assertEqual(delta["retrieved_memories"], [])
        self.assertTrue(management.revision_for(self.db, "public", "two")[1])
        reopened, after = self.turn("three", ASK, day=LATER)
        self.assertEqual(reopened["final_response"], ANSWER)
        self.assertEqual(len(after["retrieved_memories"]), 1)
        self.assertEqual(after["retrieved_memories"][0].source_turn_id, "two")
        self.assertEqual(self.model.seen, [])
        self.assertEqual(self.read("select value from memory_events where kind='emotion'"), [("现在有点紧张",)])
        for table in ("memory_events", "memory_topics", "memory_facts", "memory_turns"):
            for row in self.read(f"select * from {table}"):
                self.assertNotIn("蓝色", "".join(s.decode(errors="replace") if isinstance(s,bytes) else str(s) for s in row))

    def test_several_verbs_and_units(self):
        for ix, (original, verb, value, noun, attr) in enumerate((
            ("我做了一架蓝色纸飞机。", "做", "白色", "纸飞机", "颜色"),
            ("我买了一把红色雨伞。", "买", "深蓝色", "雨伞", "颜色"),
            ("我选了35厘米丝带。", "选", "28厘米", "丝带", "尺寸"),
            ("我刚画了一只白色水鸟。", "画", "橘色", "水鸟", "颜色"),
            ("我挑了一件黑色大衣。", "挑", "咖啡色", "大衣", "颜色"),
            ("我买了500毫升水壶。", "买", "750毫升", "水壶", "容量"),
        )):
            with self.subTest(original):
                uid = "u" + str(ix)
                self.turn("a", original, uid=uid)
                out, _ = self.turn("b", f"我更正一下，是{value}。你还记得我{verb}的是什么、什么{attr}吗？",
                                   previous=original, prior="a", uid=uid)
                self.assertEqual(out["final_response"], f"你{verb}的是{value}的{noun}。")
                later, _ = self.turn("c", f"我{verb}的{noun}是什么{attr}？", day=LATER, uid=uid)
                self.assertEqual(later["final_response"], out["final_response"])

    def test_unrelated_sources_and_mixed_actions(self):
        for text in ["我画了红色小鸟和白色蝴蝶。", "她做了一只蓝色小鹿。", "我做了两件蓝色围裙。",
                     "朋友说我买了红色雨伞。", "如果我买了绿色衣服。", "我选的是蓝色陶瓷碗吗？",
                     "今天把我做的蓝色杯子送去烧了。别记住这件事。", "我做了蓝色茶杯和盘子。",
                     "我画了红色小鸟飞走了。", "我买了红色风筝并退货了。", "我买了3号线车票。", "我养了黑色猫死了。", "我画了一只红色小鸟。明天提醒我开灯。",
                     "我买了蓝色水壶，先保密。","我做了蓝色蜗牛。听说天气变了。"]:
            with self.subTest(text):
                self.assertIsNone(edit.parse_source(text))
        for text in ("我没说错，是绿色的。你还记得我做的是什么、什么颜色吗？",
                     "她说错了，是绿色的。你还记得我做的是什么、什么颜色吗？",
                     "说错了，是绿色的。只想你听我说。", "说错了，是绿色的。你还记得我做的是什么、什么颜色吗？帮我放首歌。",
                     "说错了，是绿色的。别再回复颜色。", "说错了，是绿色的。你还记得他做的是什么、什么颜色吗？"):
            self.assertIsNone(edit.detect(text))

    def test_no_adjacency_no_write_no_hint(self):
        for i, (h, prior, when, uid) in enumerate((
            ("", "one", DAY, "public"), (FIRST, None, DAY, "public"),
            (FIRST, "other", DAY, "public"), (FIRST, "one", LATER, "public"),
            (FIRST.replace("蜗牛", "青蛙"), "one", DAY, "public"), (FIRST, "one", DAY, "elsewhere"),
        )):
            self.db = self.db.with_name(f"scope{i}.sqlite")
            self.turn("one", FIRST)
            self.model.seen.clear()
            outcome, delta = self.turn("two", FIX, previous=h, prior=prior, uid=uid, day=when)
            self.assertEqual(outcome["critic_feedback"].local_check, "待澄清")
            self.assertNotRegex(outcome["final_response"], "蓝色|蜗牛|青蛙|紧张|保存")
            self.assertEqual(delta["extracted_memories"] + delta["retrieved_memories"], [])
            self.assertEqual(self.model.seen, [])
            self.assertEqual(self.read("select value from memory_events where kind='fact'"), [("我做的蓝色陶瓷蜗牛",)])

    def test_units_predicates_and_mentions_must_agree(self):
        for i, text in enumerate(("我买了25厘米水管。", "我画了一只蓝色猫头鹰。", "我做了绿色纸船。")):
            self.db = self.db.with_name(f"veto{i}.sqlite")
            self.turn("one", text)
            out, delta = self.turn("two", FIX, previous=text, prior="one")
            self.assertEqual(out["critic_feedback"].local_check, "待澄清")
            self.assertFalse(delta["extracted_memories"])

    def test_exact_object_and_predicate_required_even_before_a_correction(self):
        for i, (statement, answer) in enumerate((("我买了一只红色风筝。", "待澄清"),
                                                 ("我画了红色风筝线。", "待澄清"),
                                                 ("我画了一只红色风筝。", "物品记录"))):
            self.db = self.db.with_name(f"noun{i}.sqlite")
            self.turn("one", statement)
            self.model.seen.clear()
            out, _ = self.turn("ask", "我画的风筝是什么颜色？")
            self.assertEqual(out["critic_feedback"].local_check, answer)
            self.assertEqual(self.model.seen, [])
            self.assertEqual("红色" in out["final_response"], answer == "物品记录")
            past, _ = self.turn("past", "我画的风筝是什么颜色？", day=date(2025, 1, 8))
            self.assertNotIn("红色", past["final_response"])

    def test_ambiguous_edit_or_future_plan_not_an_observed_change(self):
        for i, text in enumerate(("应该是", "要改成")):
            self.db = self.db.with_name(f"ambiguous{i}.sqlite")
            self.turn("one", FIRST)
            out, _ = self.turn("two", FIX.replace("，是", "，" + text), previous=FIRST, prior="one")
            self.assertEqual(out["critic_feedback"].local_check, "待澄清")
            self.assertEqual(self.read("select value from memory_events where kind='fact'"), [("我做的蓝色陶瓷蜗牛",)])

    def test_intervening_public_turn_blocks_stale_user_text(self):
        self.turn("one", FIRST)
        self.turn("other", "我捏了一个红色泥人。")
        out, _ = self.turn("two", FIX, previous=FIRST, prior="one")
        self.assertEqual(out["critic_feedback"].local_check, "待澄清")

    def test_protected_and_enrolled_profiles(self):
        state = AgentState(user_input=FIX, user_id="u", turn_id="t")
        self.assertIsNone(edit.proposal(state.model_copy(update={"off_record": True}), book=None, ops=[]))
        self.assertIsNone(edit.proposal(state, book=episode_book.Policy(arm="full"), ops=[]))
        self.assertIsNone(edit.proposal(state, book=None, ops=[object()]))
        self.turn("one", FIRST)
        self.turn("two", FIX, previous=FIRST, prior="one", off_record=True)
        self.assertEqual(self.read("select count(*) from memory_turns"), [(1,)])
        self.assertEqual(self.read("select value from memory_events where kind='fact'"), [("我做的蓝色陶瓷蜗牛",)])

    def test_forget_either_source_or_entire_profile(self):
        for idx, which in enumerate(("one", "two", None)):
            self.db = self.db.with_name(f"remove{idx}.sqlite")
            self.repair()
            self.turn("one", FIRST, uid="other")
            self.assertGreater(management.forget(self.db, "public", which), 0)
            self.assertEqual(self.read("select count(*) from companion_edit_sources"), [(0,)])
            self.assertEqual(self.read("select count(*) from memory_events where user_id='public' and kind=?",
                                       (edit.KIND,)), [(0,)])
            self.assertFalse(self.read("select key from memory_facts where user_id='public' and value like '%绿色%'"))
            self.assertEqual(self.read("select count(*) from memory_events where user_id='other'"), [(2,)])
            result, _ = self.turn("gone", ASK, day=LATER)
            self.assertNotIn("绿色", result["final_response"] or "")
            self.assertEqual(self.read("PRAGMA foreign_key_check"), [])

    def test_no_future_or_false_immediacy(self):
        self.repair()
        for i, (question, day) in enumerate(((ASK, date(2025, 1, 15)),
                (ASK.replace("上次", "刚才"), LATER), (ASK.replace("上次", "刚才"), DAY))):
            out, data = self.turn("time" + str(i), question, day=day)
            self.assertEqual(out["critic_feedback"].local_check, "待澄清")
            self.assertFalse(data["retrieved_memories"])
            self.assertNotIn("绿色", out["final_response"])

    def test_exact_retry_and_stale_retry(self):
        first, _ = self.repair()
        again, _ = self.turn("two", FIX, previous=FIRST, prior="one")
        self.assertEqual(first, again)
        self.assertEqual(self.read("select count(*) from companion_edit_sources"), [(1,)])
        with self.assertRaises(DataConflict):
            self.turn("one", FIRST)
        with self.assertRaises(DataConflict):
            self.turn("two", FIX.replace("绿色", "黄色"), previous=FIRST, prior="one")

    def test_rollback_leaves_original_and_one_pending_attempt(self):
        self.turn("one", FIRST)
        with patch.object(memory, "_save_fact", side_effect=OSError("simulated failure")):
            with self.assertRaises(OSError):
                self.turn("two", FIX, previous=FIRST, prior="one")
        self.assertEqual(self.read("select value from memory_events where kind='fact'"), [("我做的蓝色陶瓷蜗牛",)])
        self.assertEqual(self.read("select turn_id from memory_turns"), [("one",)])
        self.assertEqual(self.read("select turn_id from companion_pending"), [("two",)])
        out, _ = self.turn("two", FIX, previous=FIRST, prior="one")
        self.assertEqual(out["final_response"], ANSWER)

    def test_dont_quote_combined_data_or_trust_stale_snapshot(self):
        _, data = self.repair()
        item = data["extracted_memories"][0]
        state = AgentState(user_id="public", turn_id="two", user_input=FIX)
        self.assertFalse(grounding.supported_excerpt(f"你当时说的是「{item.value}」。", [item]))
        management.forget(self.db, "public", "one")
        with self.assertRaises(DataConflict):
            memory.verify_snapshot(self.db, state, [item])

    def test_similar_second_object_requires_clarification(self):
        self.repair()
        self.turn("more", "我做了一个白色陶瓷蜗牛。")
        outcome, _ = self.turn("later", ASK, day=LATER)
        self.assertEqual(outcome["critic_feedback"].local_check, "待澄清")
        self.assertNotRegex(outcome["final_response"], "蓝色|白色|绿色")


if __name__ == "__main__":
    unittest.main()
