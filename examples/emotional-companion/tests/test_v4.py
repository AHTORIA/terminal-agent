import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from datetime import date
from pathlib import Path
from unittest.mock import Mock

from langgraph.runtime import Runtime

from core.care import delivered_care, pending_care
from core.graph import PlannerContext, build_graph, critic_node, executor_node, memory_node, route_after_critic
from core.grounding import NO_RECORD, SAFE_REPLY
from core.local_tools import execute_mock, requested_tools
from core.memory import verify_snapshot
from core.schema import AgentState, CriticFeedback, DataConflict, MemoryEntity, ResponsePlan, TurnInput
from main import run_turn
from test_critic_routes import ScriptedModel, structured


class V4Tests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db = Path(directory.name) / "data.db"
        self.today = date(2026, 12, 9)
        self.plan = ResponsePlan(intent="回应", tone="平和", steps=["回应用户"])
        self.state = AgentState(user_id="a", turn_id="t", user_input="我们上次在哪家餐厅吃饭？", plan=self.plan)

    def runtime(self, *messages):
        return Runtime(context=PlannerContext(ScriptedModel(messages=iter(messages)), self.db, today=self.today))

    def memory(self, state, facts=()):
        result = structured("MemoryProposal", {"facts": list(facts), "lookup_terms": []})
        return memory_node(state, self.runtime(result))

    def test_unrecorded_fact_is_closed_even_with_history_or_irrelevant_records(self):
        state = self.state.model_copy(update={"chat_history": []})
        self.assertEqual(executor_node(state, self.runtime())["draft_response"], NO_RECORD)
        other = MemoryEntity(key="hobby", value="我喜欢游泳", source_turn_id="prior")
        state = state.model_copy(update={"retrieved_memories": [other]})
        for index, quote in [(0, "云杉餐厅"), (7, "我喜欢游泳"), (None, "")]:
            selection = structured("RecallSelection", {"index": index, "quote": quote})
            self.assertEqual(executor_node(state, self.runtime(selection))["draft_response"], NO_RECORD)

    def test_high_score_does_not_bypass_fact_accuracy(self):
        cases = [("你请陈墨来的。", 10, [{"entity": "陈墨", "record_index": None}]),
                 ("约在08:30。", 10, []), ("是《无据作品》。", 10, []),
                 ("我已经为你播放音乐。", 10, []), ("是那位朋友。", 5, [])]
        for draft, accuracy, claims in cases:
            with self.subTest(draft=draft):
                state = self.state.model_copy(update={"user_input": "我想聊聊", "draft_response": draft, "draft_count": 1})
                review = structured("DraftAssessment", {"max_characters": None, "base_score": 100, "comments": "测试",
                                                        "Fact_Accuracy": accuracy, "fact_claims": claims})
                result = critic_node(state, self.runtime(review))
                self.assertLess(result["critic_feedback"].Fact_Accuracy, 10)
                self.assertEqual(route_after_critic(state.model_copy(update=result)), "rewrite")
                self.assertIsNone(result["final_response"])

    def test_entities_only_in_reviewers_context_are_not_draft_assertions(self):
        state = self.state.model_copy(update={"user_input": "想聊聊", "draft_response": "我在听。", "draft_count": 1})
        fields = {"max_characters": None, "base_score": 90, "comments": "回应倾诉", "Fact_Accuracy": 10,
                  "fact_claims": [{"entity": "舒缓钢琴", "record_index": None}]}
        result = critic_node(state, self.runtime(structured("DraftAssessment", fields)))
        self.assertEqual(result["final_response"], "我在听。")

    def test_tools_are_scoped_validated_and_idempotent(self):
        state = self.state.model_copy(update={"user_input": "请在08:00提醒我带准考证，再放首歌吧。"})
        self.memory(state)
        self.assertEqual(set(requested_tools(state.user_input)), {"play_music", "set_reminder"})
        for message in ("如果我紧张，就放首歌吧", "能提醒我上次在哪家餐厅吃饭吗", "别放音乐", "他说“放首歌吧”"):
            self.assertEqual(requested_tools(message), [])
        with self.assertRaises(DataConflict):
            execute_mock(self.db, state, "set_reminder", {"time": "09:30", "task": "带准考证"})
        args = {"time": "08:00", "task": "带准考证"}
        first = execute_mock(self.db, state, "set_reminder", args)
        self.assertEqual(execute_mock(self.db, state, "set_reminder", args), first)
        with closing(sqlite3.connect(self.db)) as db:
            receipt, = db.execute("SELECT receipt FROM companion_tools").fetchone()
        self.assertEqual(json.loads(receipt), first.model_dump())

    def test_music_receipt_supports_the_displayed_action_but_not_an_invented_title(self):
        state = self.state.model_copy(update={"user_input": "我有点累，放首歌吧。", "draft_count": 1})
        self.memory(state)
        receipt = execute_mock(self.db, state, "play_music", {"mood": "放松"})
        for extra, entity, approved in [("", "模拟播放", True), ("曲名是《未提过的歌》。", "未提过的歌", False)]:
            with self.subTest(entity=entity):
                draft = "我陪你。已为你模拟播放了一段音乐。" + extra
                turn = state.model_copy(update={"tool_receipts": [receipt], "draft_response": draft})
                review = structured("DraftAssessment", {"max_characters": None, "base_score": 95,
                                    "comments": "核对回执", "Fact_Accuracy": 10,
                                    "fact_claims": [{"entity": entity, "record_index": 0}]})
                result = critic_node(turn, self.runtime(review))
                self.assertEqual(result["critic_feedback"].approved, approved)
                self.assertEqual(result["final_response"], draft if approved else None)

    def test_verified_music_rewrite_still_obeys_length_and_requires_its_own_receipt(self):
        state = self.state.model_copy(update={"user_input": "放首歌吧", "draft_response": "初稿", "draft_count": 1})
        self.memory(state)
        receipt = execute_mock(self.db, state, "play_music", {"mood": "放松"})
        state = state.model_copy(update={"tool_receipts": [receipt], "stored_turn": True,
                                         "critic_feedback": CriticFeedback(score=70, Fact_Accuracy=5, comments="核对事实")})
        rewrite = executor_node(state, self.runtime())
        self.assertEqual(rewrite["tool_receipts"], [receipt])
        state = state.model_copy(update=rewrite)
        for limit, approved in [(None, True), (2, False)]:
            review = structured("DraftAssessment", {"base_score": 94, "comments": "内容恰当", "Fact_Accuracy": 8,
                                                    "max_characters": limit, "fact_claims": []})
            feedback = critic_node(state, self.runtime(review))["critic_feedback"]
            self.assertEqual((feedback.Fact_Accuracy, feedback.approved), (10, approved))
        with self.assertRaises(DataConflict):
            critic_node(state.model_copy(update={"user_id": "another-user"}), self.runtime())

    def test_care_is_dated_user_scoped_and_delivered_once(self):
        seed = self.state.model_copy(update={"user_input": "我明天考高数，好紧张，放首歌吧"})
        self.memory(seed)
        later = seed.model_copy(update={"turn_id": "later", "user_input": "我来啦"})
        self.assertIsNone(pending_care(self.db, seed, self.today))
        self.assertIsNone(pending_care(self.db, later.model_copy(update={"user_id": "b"}), self.today))
        self.assertIsNone(pending_care(self.db, later, date(2026, 12, 11)))
        task = pending_care(self.db, later, self.today)
        self.assertEqual((task.quote, task.due_on), ("我明天考高数", "2026-12-10"))
        delivered_care(self.db, later.model_copy(update={"care_task": task}))
        self.assertIsNone(pending_care(self.db, later.model_copy(update={"turn_id": "again"}), self.today))

    def test_cancelled_task_is_never_delivered(self):
        self.memory(self.state.model_copy(update={"user_input": "我明天有面试"}))
        later = self.state.model_copy(update={"turn_id": "cancel", "user_input": "面试取消了"})
        self.memory(later)
        greeting = later.model_copy(update={"turn_id": "hello", "user_input": "我来啦"})
        self.assertIsNone(pending_care(self.db, greeting, self.today))
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("SELECT cancelled, delivered_turn FROM companion_tasks").fetchone(), (1, None))

    def test_current_intent_controls_care_in_final_reply_and_database(self):
        seed = "我明天考高数"
        cases = [
            ("pause", "先不聊考试了，帮我看这道题", "open_chat", "把题目发给我吧。", False),
            ("lesson", "帮我解释概率密度", "skip", "概率密度曲线在一个区间下的面积就是落在该区间的概率。", False),
            ("anxiety", "想到明天的高数考试，我还是有点慌", "same_topic", "明天要考高数了，你最担心哪一部分？", True),
            ("hello", "我又来啦。", "skip", "欢迎回来。", True),
            ("hello_lesson", "我又来啦。帮我解释概率密度", "skip", "概率密度可以用面积来理解。", False),
        ]
        graph = build_graph()
        for user, message, scope, draft, expect_check_in in cases:
            with self.subTest(user=user):
                self.memory(AgentState(user_id=user, turn_id="seed", user_input=seed, plan=self.plan))
                turn = TurnInput(user_id=user, turn_id="followup", user_input=message,
                                 chat_history=[{"role": "user", "content": seed}])
                plan = structured("ResponsePlan", {**self.plan.model_dump(), "care_scope": scope})
                # 即使检索也命中考试记忆，换题后仍应直接答复。
                memory = structured("MemoryProposal", {"facts": [], "lookup_terms": ["高数"]})
                review = structured("DraftAssessment", {"base_score": 95, "max_characters": None, "comments": "通过"})
                reply = graph.invoke(turn, context=self.runtime(plan, memory, draft, review).context)["final_response"]
                with closing(sqlite3.connect(self.db)) as db:
                    rows = db.execute("SELECT cancelled, delivered_turn FROM companion_tasks WHERE user_id=?",
                                      (user,)).fetchall()
                self.assertIn(draft, reply)
                if expect_check_in:
                    self.assertIn(seed, reply)
                    self.assertEqual(rows, [(0, "followup")])
                else:
                    self.assertEqual((reply, rows), (draft, [(0, None)]))

    def test_skipped_task_can_be_delivered_in_a_later_open_chat(self):
        self.memory(self.state.model_copy(update={"turn_id": "seed", "user_input": "我明天考高数"}))
        turn = TurnInput(user_id="a", turn_id="vent", user_input="和室友闹别扭了，我想讲讲。")
        plan = structured("ResponsePlan", {**self.plan.model_dump(), "care_scope": "same_topic"})
        memory = structured("MemoryProposal", {"facts": [], "lookup_terms": ["室友"]})
        draft = "你们之间发生什么了？我在听。"
        review = structured("DraftAssessment", {"base_score": 95, "max_characters": None, "comments": "通过"})
        graph = build_graph()
        reply = graph.invoke(turn, context=self.runtime(plan, memory, draft, review).context)["final_response"]
        self.assertEqual(reply, draft)
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("SELECT cancelled, delivered_turn FROM companion_tasks").fetchall(), [(0, None)])
        turn = TurnInput(user_id="a", turn_id="chat", user_input="今天想随便聊聊。")
        plan = structured("ResponsePlan", {**self.plan.model_dump(), "care_scope": "open_chat"})
        memory = structured("MemoryProposal", {"facts": [], "lookup_terms": []})
        reply = graph.invoke(turn, context=self.runtime(plan, memory, "好呀。", review).context)["final_response"]
        self.assertIn("我明天考高数", reply)
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("SELECT cancelled, delivered_turn FROM companion_tasks").fetchall(), [(0, "chat")])

    def test_writer_cannot_reintroduce_deferred_check_in_after_answering(self):
        self.memory(self.state.model_copy(update={"turn_id": "seed", "user_input": "我明天考高数"}))
        turn = TurnInput(user_id="a", turn_id="lesson", user_input="帮我解释概率密度",
                         chat_history=[{"role": "user", "content": "我明天考高数"}])
        plan = structured("ResponsePlan", {**self.plan.model_dump(), "care_scope": "skip"})
        memory = structured("MemoryProposal", {"facts": [], "lookup_terms": []})
        answer = "积分给出落在该区间的概率。想看例题的话可以继续问我。"
        aside = "祝你高数考试顺利！"
        score = {"base_score": 95, "max_characters": None, "comments": "已解释概念"}
        review = structured("DraftAssessment", score)
        context = self.runtime(plan, memory, answer + aside, review, answer, review).context
        self.assertEqual(build_graph().invoke(turn, context=context)["final_response"], answer)
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("SELECT cancelled, delivered_turn FROM companion_tasks").fetchall(), [(0, None)])

    def test_requested_wish_about_same_activity_is_kept(self):
        self.memory(self.state.model_copy(update={"turn_id": "seed", "user_input": "我明天有面试"}))
        turn = TurnInput(user_id="a", turn_id="message", user_input="帮我给去面试的朋友写一句祝福。")
        memory = structured("MemoryProposal", {"facts": [], "lookup_terms": []})
        review = structured("DraftAssessment", {"base_score": 95, "max_characters": None, "comments": "通过"})
        answer = "祝你面试顺利！"
        context = self.runtime(structured("ResponsePlan", self.plan.model_dump()), memory, answer, review).context
        self.assertEqual(build_graph().invoke(turn, context=context)["final_response"], answer)
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("SELECT cancelled, delivered_turn FROM companion_tasks").fetchall(), [(0, None)])

    def test_conflicting_extraction_falls_back_through_public_cli_turn(self):
        turn = TurnInput(user_id="a", turn_id="contradiction", user_input="我的代号是银杉。我的代号是花楸。")
        proposal = structured("MemoryProposal", {"facts": [{"key": "alias", "value": "银杉"},
                                                            {"key": "alias", "value": "花楸"}], "lookup_terms": []})
        context = self.runtime(structured("ResponsePlan", self.plan.model_dump()), proposal).context
        with redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(run_turn(build_graph(), context, turn, True, True), SAFE_REPLY)
        self.assertNotIn("花楸", stdout.getvalue())
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM companion_all_facts").fetchone(), (0,))

    def test_terminal_conflict_hides_partial_output_and_old_evidence(self):
        self.memory(self.state)
        other = MemoryEntity(key="name", value="内部争议值", source_turn_id="old")
        with self.assertRaises(DataConflict):
            verify_snapshot(self.db, self.state, [other])
        def events(*args, **kwargs):
            yield {"executor": {"draft_response": "内部争议值", "draft_count": 1}}
            raise DataConflict("内部争议值")
        graph = Mock()
        graph.stream = events
        output = io.StringIO()
        with redirect_stdout(output):
            final = run_turn(graph, self.runtime().context, TurnInput(**self.state.model_dump()), True, True)
        self.assertEqual(final, SAFE_REPLY)
        self.assertNotIn("内部争议值", output.getvalue())
