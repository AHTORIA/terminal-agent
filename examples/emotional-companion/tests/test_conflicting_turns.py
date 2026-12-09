import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from langgraph.runtime import Runtime

from core.graph import PlannerContext, build_graph, critic_node, memory_node
from core.schema import AgentState, ChatMessage, ResponsePlan, TurnInput
from test_critic_routes import ScriptedModel, structured


class ConflictingTurnTests(unittest.TestCase):
    plan = ResponsePlan(intent="陪伴", tone="温和", steps=["回应用户"])

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.database = Path(directory.name) / "history.sqlite3"

    def memory(self, turn: str, text: str, facts: dict[str, str | None]):
        proposal = structured("MemoryProposal", {
            "facts": [{"key": k, "value": v} for k, v in facts.items()], "lookup_terms": [],
        })
        model = ScriptedModel(messages=iter([proposal]))
        state = AgentState(user_id="a", turn_id=turn, user_input=text, plan=self.plan)
        return memory_node(state, Runtime(context=PlannerContext(model, self.database)))

    def test_temporary_name_and_recall_requests_cannot_overwrite_source(self) -> None:
        self.memory("seed", "以后叫我队长。", {"preferred_name": "队长"})
        transient = self.memory("pause", "这轮先别叫我队长，只回收到。", {"preferred_name": "收"})
        self.assertEqual(transient["extracted_memories"], [])
        query = "用我平时的称呼向我问好"
        recalled = self.memory("fresh-session", query, {"preferred_name": query})
        self.assertEqual(recalled["extracted_memories"], [])
        actual, = recalled["retrieved_memories"]
        self.assertEqual((actual.value, actual.source_turn_id), ("队长", "seed"))
        corrected = self.memory("change", "这轮先别叫我队长。以后叫我阿岚。", {"preferred_name": "阿岚"})
        self.assertEqual(corrected["extracted_memories"][0].value, "阿岚")

    def test_one_off_style_is_not_persisted_under_a_new_key(self) -> None:
        self.memory("seed", "以后回复最多30字。", {"reply_length": "以后回复最多30字"})
        query = "我搞砸了汇报。多说点话，但这轮回复最多五个字。"
        pause = self.memory("once", query, {"new_summary": query, "reply_length": "五个字"})
        self.assertEqual(pause["extracted_memories"], [])
        self.assertEqual(pause["retrieved_memories"][0].source_turn_id, "seed")
        mixed = self.memory("both", "我的猫叫白雪。但本轮回复最多五个字。",
                            {"pet_name": "白雪", "some_style": "五个字"})
        self.assertEqual([m.key for m in mixed["extracted_memories"]], ["pet_name"])
        trip = self.memory("trip", "这次回上海看猫。", {"trip": "回上海看猫"})
        self.assertEqual(trip["extracted_memories"][0].value, "回上海看猫")

    def test_literal_confirmation_rejects_partial_reply_despite_high_model_score(self) -> None:
        cases = [
            ("这轮别用称呼，只回收到。", "收。", "收到", False),
            ("这轮别用称呼，只回收到。", "收到", "收到", True),
            ("请只回复「辛苦了！」", "辛苦了", "辛苦了！", False),
            ("如果我再提到加班，只回复「辛苦了！」", "好的", None, True),
            ("别只回收到。", "我想听你继续说", None, True),
            ("只回复五个字。", "我在你身边", None, True),
        ]
        for question, draft, literal, accepted in cases:
            with self.subTest(question=question, draft=draft):
                state = AgentState(user_id="a", turn_id="t", user_input=question, plan=self.plan,
                                   draft_count=1, draft_response=draft)
                verdict = structured("DraftAssessment", {"base_score": 100, "max_characters": None,
                                                        "comments": "内容通过"})
                model = ScriptedModel(messages=iter([verdict]))
                update = critic_node(state, Runtime(context=PlannerContext(model)))
                self.assertEqual(model.requests[-1].get("required_reply"), literal)
                self.assertEqual(update["critic_feedback"].approved, accepted)
                self.assertEqual(update["final_response"], draft if accepted else None)
                if not accepted:
                    self.assertIn(literal, update["critic_feedback"].comments)

    def test_accepted_boundary_feedback_uses_the_server_count(self) -> None:
        state = AgentState(user_id="a", turn_id="boundary", user_input="安慰我，最多五个字。",
                           plan=self.plan, draft_count=1, draft_response="我在你身边")
        verdict = structured("DraftAssessment", {"base_score": 100, "max_characters": 5,
                                                "comments": "实际六个字，请重写。"})
        update = critic_node(state, Runtime(context=PlannerContext(ScriptedModel(messages=iter([verdict])))))
        self.assertEqual(update["final_response"], "我在你身边")
        self.assertIn("实际 5 字，上限 5 字", update["critic_feedback"].comments)
        self.assertNotIn("重写", update["critic_feedback"].comments)

    def test_direct_command_and_reported_speech_through_the_graph(self) -> None:
        analysis = "他的语气很直接，像是在要求对方简短确认。"
        questions = [
            ("只回收到", "收到", "收到"),
            ("他当时对我说，只回收到，请分析他的语气", None, analysis),
            ("请分析我同事昨天那句话的语气。他当时对我说，只回收到。", None, analysis),
        ]
        for index, (question, literal, expected) in enumerate(questions):
            with self.subTest(question=question):
                verdict = structured("DraftAssessment", {"base_score": 100, "max_characters": None,
                                                        "comments": "符合本轮意图。"})
                drafts = ["收到。", "收到"] if literal else [analysis] * 3
                messages = [structured("ResponsePlan", self.plan.model_dump()),
                            structured("MemoryProposal", {"facts": [], "lookup_terms": []})]
                for draft in drafts:
                    messages.extend([draft, verdict])
                model = ScriptedModel(messages=iter(messages))
                turn = TurnInput(user_id="probe", turn_id=str(index), user_input=question)
                events = list(build_graph().stream(turn, context=PlannerContext(model, self.database),
                                                   stream_mode="updates"))
                reviews = [event["critic"] for event in events if "critic" in event]
                self.assertEqual([r["critic_feedback"].score for r in reviews], [79, 100] if literal else [100])
                self.assertEqual(reviews[-1]["final_response"], expected)
                # Planner、Executor 和 Critic 共用同一归属；Memory 不参与逐字判定。
                for request in [model.requests[0], *model.requests[2:]]:
                    self.assertEqual(request.get("required_reply"), literal)
                    self.assertEqual(request.get("reported_reply"), None if literal else "收到")
                    if literal:
                        self.assertEqual(request["user_input"], question)
                    else:
                        self.assertIn("说话人要求当时的听话人只用「收到」作答", request["user_input"])
                self.assertEqual(model.requests[1]["user_input"], question)

    def test_later_direct_instruction_has_its_own_speaker_scope(self) -> None:
        cases = [
            ("老师当时对我说：\n只回收到。", "收到", None),
            ("他说：“只回收到”。请分析他的语气。", "收到", None),
            ("他跟我说，只回收到。现在轮到你了，只回好的。", "收到", "好的"),
            ("我是说，只回收到。", None, "收到"),
        ]
        for question, quoted, direct in cases:
            with self.subTest(question=question):
                state = AgentState(user_id="a", turn_id="scope", user_input=question, plan=self.plan,
                                   draft_count=1, draft_response=direct or "他的要求听起来很直接。")
                verdict = structured("DraftAssessment", {"base_score": 100, "max_characters": None,
                                                        "comments": "回应了用户。"})
                model = ScriptedModel(messages=iter([verdict]))
                update = critic_node(state, Runtime(context=PlannerContext(model)))
                self.assertEqual((model.requests[-1].get("reported_reply"), model.requests[-1].get("required_reply")),
                                 (quoted, direct))
                self.assertEqual(update["final_response"], state.draft_response)

    def test_absence_markers_do_not_discard_real_facts_or_admit_inventions(self) -> None:
        statement = "平常我低落时，希望你多说几句安慰我。"
        update = self.memory("tone", statement, {"preferred_name": "none", "reply_length": "NULL",
                                                "support": statement})
        self.assertEqual([(m.key, m.value) for m in update["extracted_memories"]], [("support", statement)])
        literal = self.memory("name", "以后叫我none。", {"preferred_name": "none"})
        self.assertEqual(literal["extracted_memories"][0].value, "none")

    def test_unsupported_candidates_do_not_drop_valid_facts_on_either_side(self) -> None:
        statement = "以后叫我小岚。《松风》的答辩场地是青竹厅。"
        facts = {"preferred_name": "小岚", "invented": "月桂厅", "no_value": "", "null_value": None,
                 "whitespace": "  ", "venue": "《松风》的答辩场地是青竹厅"}
        update = self.memory("mixed", statement, facts)
        expected = [("preferred_name", "小岚", "mixed"), ("venue", facts["venue"], "mixed")]
        self.assertEqual([(m.key, m.value, m.source_turn_id) for m in update["extracted_memories"]], expected)
        self.assertEqual(update["retrieved_memories"], [])
        # 用另一份候选结果重试，仍应读回首次提交的结果。
        self.assertEqual(self.memory("mixed", statement, {"nickname": "另一个名字"}), update)
        with closing(sqlite3.connect(self.database)) as db:
            rows = db.execute("SELECT key, value, source_turn_id FROM companion_all_facts ORDER BY key").fetchall()
            self.assertEqual(rows, expected)
            receipts = [json.loads(row[0]) for row in db.execute("SELECT result FROM memory_turns")]
            self.assertEqual(receipts, [{"extracted_memories": [m.model_dump() for m in update["extracted_memories"]],
                                         "retrieved_memories": []}])

    def test_long_question_goes_to_critic_with_empty_memory(self) -> None:
        fixture = Path(__file__).parent / "results" / "venue-grounding-before.json"
        question = json.loads(fixture.read_text(encoding="utf8"))["question"]
        clarification = "抱歉，我目前没有相关记录"
        replies = [structured("ResponsePlan", self.plan.model_dump()),
                   structured("MemoryProposal", {"facts": [{"key": "dissertation_hall", "value": "《星桥》的答辩场地是月桂厅"}],
                                                 "lookup_terms": []}),
                   clarification,
                   structured("VenueAssessment", {"base_score": 90, "max_characters": 30,
                                                  "comments": "缺少场地记录，已请求确认。", "venue_claims": []})]
        turn = TurnInput(user_id="a", turn_id="query", user_input=question)
        model = ScriptedModel(messages=iter(replies))
        events = list(build_graph().stream(turn, context=PlannerContext(model, self.database), stream_mode="updates"))
        self.assertEqual([next(iter(event)) for event in events], ["planner", "memory", "Proactive_Check", "executor", "critic"])
        empty = {"extracted_memories": [], "retrieved_memories": []}
        self.assertEqual(events[1]["memory"], empty)
        self.assertEqual(events[-1]["critic"]["final_response"], clarification)
        self.assertEqual(self.memory("query", question, {}), empty)
        with closing(sqlite3.connect(self.database)) as db:
            for table in ("memory_facts", "memory_title_facts"):
                self.assertEqual(db.execute(f"SELECT COUNT(*) FROM {table}").fetchone(), (0,))
            rows = db.execute("SELECT result FROM memory_turns").fetchall()
            self.assertEqual([json.loads(row[0]) for row in rows], [empty])

    def test_bare_one_sentence_request_requires_durable_scope_for_persistence(self) -> None:
        phrase = "一句话就好"
        for key in ("reply_length", "style_hint"):
            with self.subTest(key=key):
                question = f"以后叫我小岚。《星桥》的答辩在哪个厅？{phrase}。"
                update = self.memory(key, question, {key: phrase, "preferred_name": "小岚"})
                self.assertEqual([m.key for m in update["extracted_memories"]], ["preferred_name"])
        for index, durable in enumerate(("以后回复都用一句话", "以后回复时，一句话就好")):
            value = phrase if index else durable
            saved = self.memory(f"durable-{index}", durable, {"reply_length": value})
            self.assertEqual(saved["extracted_memories"][0].value, value)

    def test_all_history_consumers_keep_the_same_suffix_and_current_input(self) -> None:
        pair = [ChatMessage(role="user", content='最近的“引语”'), ChatMessage(role="assistant", content="收到")]
        expected = [m.model_dump() for m in pair]
        budget = len(json.dumps(expected, ensure_ascii=False).encode("utf-8"))
        history = [ChatMessage(role="user", content="过往" * 9000),
                   ChatMessage(role="assistant", content="旧回应"), *pair]
        for allowance, suffix in [(budget, expected), (budget - 1, []), (0, [])]:
            with self.subTest(allowance=allowance):
                model = ScriptedModel(messages=iter([
                    structured("ResponsePlan", self.plan.model_dump()),
                    structured("MemoryProposal", {"facts": [], "lookup_terms": []}),
                    "我在", structured("DraftAssessment", {"base_score": 95, "max_characters": None,
                                                         "comments": "回应了用户"}),
                ]))
                request = TurnInput(user_id="a", turn_id=str(allowance), user_input="说句话陪陪我。",
                                    chat_history=history)
                result = build_graph().invoke(request, context=PlannerContext(model, self.database, allowance))
                self.assertEqual(result["final_response"], "我在")
                consumers = [p for p in model.requests if "chat_history" in p]
                self.assertEqual(len(consumers), 3)
                for payload in consumers:
                    self.assertEqual(payload["chat_history"], suffix)
                    self.assertEqual(payload["user_input"], request.user_input)
                self.assertEqual(request.chat_history, history)
