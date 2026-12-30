import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from typing import Any

from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.runtime import Runtime

from core.graph import PlannerContext, build_graph, memory_node
from core.schema import AgentState, MemoryUpdate, ResponsePlan, TurnInput
from test_critic_routes import ScriptedModel, structured


class PreferenceRecallTests(unittest.TestCase):
    plan = ResponsePlan(intent="打招呼", tone="自然", steps=["使用称呼"])
    preferences = {"preferred_name": "青柚七号", "reply_length": "以后回复不超过10字"}

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db = Path(directory.name) / "memory.sqlite3"

    def step(self, user: str, turn: str, facts: dict[str, str], terms: list[str], question: str = "") -> MemoryUpdate:
        proposal = structured("MemoryProposal", {
            "facts": [{"key": key, "value": value} for key, value in facts.items()],
            "lookup_terms": terms,
        })
        # Seed a declared name just as the documented conversation does.
        # A raw candidate value in the user's text is not a name instruction.
        seed = "。".join(f"请叫我{value}" if key == "preferred_name" else value
                        for key, value in facts.items())
        state = AgentState(user_id=user, turn_id=turn, user_input=question or seed or "问好", plan=self.plan)
        model = ScriptedModel(messages=iter([proposal]))
        return memory_node(state, Runtime(context=PlannerContext(model, self.db)))

    def test_always_recall_exact_key_for_same_user(self) -> None:
        self.step("A", "seed", self.preferences, [])
        self.step("B", "seed", {"note": "reply_length"}, [])
        for i, terms in enumerate([[], ["preferred_name"], ["reply_length", "preferred_name"]]):
            hits = self.step("A", str(i), {}, terms)["retrieved_memories"]
            keys = [m.key for m in hits]
            self.assertEqual(keys.count("reply_length"), 1)
            self.assertEqual(hits[0].source_turn_id, "seed")
            self.assertEqual("preferred_name" in keys, "preferred_name" in terms)
        self.assertEqual(self.step("B", "query", {}, [])["retrieved_memories"], [])

    def test_correction_and_replay_preserve_provenance(self) -> None:
        seed = self.step("A", "seed", self.preferences, ["reply_length"])
        self.assertEqual(seed["retrieved_memories"], [])
        original = self.step("A", "query", {}, [])
        corrected = self.step("A", "edit", {"reply_length": "以后不超过20字"}, ["reply_length"])
        self.assertEqual(corrected["retrieved_memories"], [])
        self.assertEqual(self.step("A", "query", {}, []), original)
        latest, = self.step("A", "latest", {}, [])["retrieved_memories"]
        self.assertEqual((latest.value, latest.source_turn_id), ("以后不超过20字", "edit"))

    def test_keep_five_hit_budget_and_normal_order(self) -> None:
        facts = {f"topic_{n}": f"主题{n}" for n in range(6)}
        self.step("A", "seed", {**self.preferences, **facts}, [])
        self.step("B", "seed", facts, [])
        terms = ["主题", "topic_5"]
        ranked = self.step("B", "query", {}, terms)["retrieved_memories"]
        reserved = self.step("A", "query", {}, terms)["retrieved_memories"]
        self.assertEqual([m.key for m in ranked], ["topic_5", "topic_0", "topic_1", "topic_2", "topic_3"])
        self.assertEqual([m.key for m in reserved], ["reply_length", *(m.key for m in ranked[:4])])

    def test_unquoted_prior_value_only_recalls_the_current_users_original_record(self) -> None:
        self.step("A", "seed", {"topic": "喜欢看星星"}, [])
        self.step("B", "seed", {"pet_name": "团子"}, [])
        proposal = {"topic": "星星", "pet_name": "团子", "preferred_name": "小岚"}
        update = self.step("A", "query", proposal, [], "以后叫我小岚。你还记得我的喜好吗？")
        self.assertEqual([(m.key, m.value) for m in update["extracted_memories"]], [("preferred_name", "小岚")])
        self.assertEqual([(m.key, m.value, m.source_turn_id) for m in update["retrieved_memories"]],
                         [("topic", "喜欢看星星", "seed")])
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("SELECT value FROM companion_all_facts WHERE user_id='A' AND key='pet_name'").fetchall(), [])

    def test_named_revisit_uses_current_user_evidence_without_lookup_terms(self) -> None:
        facts = {"venue": "《星桥》的场地是纸鸢厅", "next_venue": "《星桥二期》的场地是琥珀厅"}
        self.step("A", "start", facts, [])
        self.step("B", "start", {"venue": "《星桥》的场地是松果厅"}, [])
        correction = {"venue": "《星桥》的场地改为月桂厅"}
        update = self.step("A", "edit", correction, [])
        self.assertEqual(update["retrieved_memories"], [])
        def query(turn: str, title: str) -> list[tuple[str, str]]:
            found = self.step("A", turn, {}, [], f"又聊到{title}，在哪里？")["retrieved_memories"]
            return [(m.value, m.source_turn_id) for m in found]
        self.assertEqual(query("again", "《星桥》"), [(correction["venue"], "edit")])
        self.assertEqual(query("other", "《星桥二期》"), [(facts["next_venue"], "start")])
        self.assertEqual(query("new", "《星》"), [])
        self.step("A", "later", {"venue": "《星桥》的场地改为红豆厅"}, [])
        self.assertEqual(query("again", "《星桥》"), [(correction["venue"], "edit")])

    def test_named_fact_survives_generic_matches_and_keeps_the_budget(self) -> None:
        generic = {f"topic_{i}": f"讨论过的会场{i}" for i in range(6)}
        named = {"venue": "《星桥》的会场是月桂厅"}
        self.step("A", "seed", {**generic, **named, **self.preferences}, [])
        hits = self.step("A", "return", {}, ["会场", "topic_5"], "《星桥》《星桥》的会场？")["retrieved_memories"]
        self.assertEqual([m.key for m in hits], ["reply_length", "venue", "topic_5", "topic_0", "topic_1"])

    def test_question_does_not_replace_the_answer_but_a_separate_correction_can(self) -> None:
        self.step("A", "start", {"venue": "《哪吒》的展映地点是月桂厅"}, [])
        question = "能提醒我《哪吒》的展映地点在哪个厅吗？"
        bad = {"venue": "《哪吒》的展映地点在哪个厅"}
        recall = self.step("A", "ask", bad, [], question)
        self.assertEqual(recall["extracted_memories"], [])
        self.assertEqual([m.source_turn_id for m in recall["retrieved_memories"]], ["start"])
        new = "《哪吒》的展映地点改为晴空厅"
        mixed = self.step("A", "edit", {"venue": new, "time": "《哪吒》几点开场"}, [],
                          new + "。《哪吒》几点开场？")
        self.assertEqual([m.value for m in mixed["extracted_memories"]], [new])

    def test_short_venue_questions_cannot_overwrite_the_saved_location(self):
        self.step("A", "start", {"venue": "《哪吒》的展映地点是月桂厅"}, [])
        for i, text in enumerate(("《哪吒》的展映在哪", "《哪吒》的展映地点在哪")):
            recall = self.step("A", f"ask{i}", {"venue": text}, [], text + "？")
            self.assertEqual(recall["extracted_memories"], [])
            self.assertEqual([m.source_turn_id for m in recall["retrieved_memories"]], ["start"])

    def test_same_attribute_on_two_titles_preserves_legacy_data_and_source(self) -> None:
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("CREATE TABLE memory_facts(user_id TEXT, key TEXT, value TEXT, source_turn_id TEXT, "
                       "PRIMARY KEY(user_id,key))")
            db.execute("INSERT INTO memory_facts VALUES('A','venue','《星桥》的会场是纸鸢厅','old')")
        self.step("A", "other", {"venue": "琥珀厅"}, [], "《白帆》的会场是琥珀厅")
        self.step("A", "edit", {"venue": "月桂厅"}, [], "更正：《星桥》的会场改为月桂厅")
        found = self.step("A", "both", {}, [], "再看看《星桥》和《白帆》")["retrieved_memories"]
        self.assertEqual({(m.value, m.source_turn_id) for m in found},
                         {("更正：《星桥》的会场改为月桂厅", "edit"), ("《白帆》的会场是琥珀厅", "other")})
        self.assertEqual(self.step("B", "both", {}, [], "《星桥》《白帆》")["retrieved_memories"], [])

    def test_graph_rewrites_only_when_limit_is_active(self) -> None:
        self.step("A", "seed", self.preferences, [])

        class ReviewFixture(ScriptedModel):
            def _generate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
                payload = json.loads(str(messages[-1].content))
                if "draft_response" not in payload:
                    return super()._generate(messages, **kwargs)
                saved = any(m["key"] == "reply_length" for m in payload["retrieved_memories"])
                limit = 50 if "50字" in payload["user_input"] else (10 if saved else None)
                review = structured("DraftAssessment", {"max_characters": limit, "base_score": 95, "comments": "符合问候意图。"})
                return ChatResult(generations=[ChatGeneration(message=review)])

        for turn, question, expected in [("normal", "请问好。", [65, 95]), ("override", "这次可写50字。", [95])]:
            with self.subTest(turn=turn):
                drafts = ["青柚七号，见到你真高兴", "青柚七号，你好！"]
                replies = [structured("ResponsePlan", self.plan.model_dump()),
                           structured("MemoryProposal", {"facts": [], "lookup_terms": ["preferred_name"]}), *drafts]
                events = list(build_graph().stream(
                    TurnInput(user_id="A", turn_id=turn, user_input=question),
                    context=PlannerContext(ReviewFixture(messages=iter(replies)), self.db), stream_mode="updates",
                ))
                reviews = [event["critic"] for event in events if "critic" in event]
                self.assertEqual([r["critic_feedback"].score for r in reviews], expected)
                self.assertEqual(reviews[-1]["final_response"], drafts[len(expected) - 1])
                self.assertEqual(sum("memory" in event for event in events), 1)

    def test_explicit_recall_needs_evidence_even_when_planner_misses_it(self) -> None:
        from core.grounding import NO_RECORD, recall_question

        question = "你还记得我说比赛前希望你怎么做吗？"
        for text in (question, "你记得我提到乘夜车时喜欢怎样安排吗", "还记得我想如何过生日？"):
            self.assertTrue(recall_question(AgentState(user_id="A", turn_id="q", user_input=text, plan=self.plan)))
        for text in ("记得我喜欢听歌。", "你还记得我说的那场比赛，今天我赢了！", "她问：你记得我说过这句话吗？",
                     "这句话怎么改：『你还记得我希望怎样过节吗？』", "你觉得我应该怎么做？"):
            self.assertFalse(recall_question(AgentState(user_id="A", turn_id="q", user_input=text, plan=self.plan)))
        responses = [
            structured("ResponsePlan", self.plan.model_dump()),
            structured("MemoryProposal", dict(facts=[], lookup_terms=[])),
            "我记得你想听鼓励。",
            structured("DraftAssessment", dict(base_score=100, comments="通过", max_characters=None)),
        ]
        model = ScriptedModel(messages=iter(responses))
        result = build_graph().invoke(TurnInput(user_id="A", turn_id="ask", user_input=question),
                                      context=PlannerContext(model, self.db))
        self.assertEqual(result["final_response"], NO_RECORD)
        self.assertEqual(len(model.requests), 2)

    def test_recover_one_specific_user_quote_when_model_term_is_too_long(self) -> None:
        value = "如果我坐夜班车，请让我自己选歌"
        self.step("A", "one", dict(travel=value), [])
        self.step("B", "two", dict(travel="夜班车上我喜欢听雨"), [])
        question = "你还记得我提到坐夜班车时希望你怎么做吗？"
        for i, terms in enumerate([[], ["坐夜班车时希望你怎么做"]]):
            hits = self.step("A", f"read-{i}", {}, terms, question)["retrieved_memories"]
            self.assertEqual([(row.value, row.source_turn_id) for row in hits], [(value, "one")])
        self.assertFalse(self.step("C", "other", {}, [], question)["retrieved_memories"])
        self.assertFalse(self.step("A", "share", {}, [], "今天坐夜班车。")["retrieved_memories"])
        self.step("A", "second", dict(another="我坐夜班车时喜欢看书"), [])
        self.assertFalse(self.step("A", "ambiguous", {}, [], question)["retrieved_memories"])

    def test_recall_question_cannot_install_its_own_suggested_answer(self) -> None:
        initial = "我周末喜欢打球"
        self.step("A", "one", dict(hobby=initial), [])
        update = self.step("A", "two", dict(hobby="骑马"), ["hobby"],
                           "你记得我说周末爱骑马，还是喜欢打球吗？")
        self.assertFalse(update["extracted_memories"])
        self.assertEqual([f.value for f in update["retrieved_memories"]], [initial])
        # A comma inside the lookup is not a separate assertion.
        update = self.step("A", "three", dict(hobby="露营"), ["hobby"],
                           "你还记得我提到周末去露营，后来怎样了吗？")
        self.assertFalse(update["extracted_memories"])
        self.assertEqual([f.value for f in update["retrieved_memories"]], [initial])
