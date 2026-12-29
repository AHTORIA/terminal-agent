"""A retired check-in must not serve as a current plan in personal recall."""
import io
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from datetime import date
from pathlib import Path

from langgraph.runtime import Runtime

from core.care import delivered_care, pending_care
from core.graph import PlannerContext, build_graph, memory_node
from core.grounding import NO_RECORD, SAFE_REPLY
from core.memory import verify_snapshot
from core.schema import AgentState, DataConflict, ResponsePlan, TurnInput
from main import run_turn
from test_critic_routes import ScriptedModel, structured


class RetiredTaskTests(unittest.TestCase):
    today = date(2026, 12, 8)
    plan = ResponsePlan(intent="核对安排", tone="自然", steps=["核对"], personal_fact_query=True)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db = Path(directory.name) / "companion.sqlite3"
        self.graph = build_graph()

    def write(self, turn, text, user="a"):
        state = AgentState(user_id=user, turn_id=turn, user_input=text, plan=self.plan)
        proposal = structured("MemoryProposal", {"facts": [], "lookup_terms": []})
        context = PlannerContext(ScriptedModel(messages=iter([proposal])), self.db, today=self.today)
        return memory_node(state, Runtime(context=context))

    def ask(self, turn, *, user="a", retry=False):
        replies = [structured("ResponsePlan", self.plan.model_dump())]
        if not retry:
            replies.append(structured("MemoryProposal", {"facts": [], "lookup_terms": ["面试"]}))
        replies.extend([structured("RecallSelection", {"index": 0, "quote": "我明天面试"}),
                        structured("DraftAssessment", {"base_score": 95, "max_characters": None, "comments": "核对"})])
        model = ScriptedModel(messages=iter(replies))
        question = TurnInput(user_id=user, turn_id=turn, user_input="我明天有什么安排？")
        with redirect_stdout(io.StringIO()):
            reply = run_turn(self.graph, PlannerContext(model, self.db, today=self.today), question, False)
        return reply, [p["records"] for p in model.requests if "records" in p]

    def test_cancelled_before_or_after_delivery_is_no_longer_an_answer(self):
        for user in ("pending", "delivered"):
            with self.subTest(user=user):
                self.write("seed", "我明天面试", user)
                state = AgentState(user_id=user, turn_id="hello", user_input="我来啦")
                if user == "delivered":
                    task = pending_care(self.db, state, self.today)
                    self.assertIsNotNone(task)
                    delivered_care(self.db, state.model_copy(update={"care_task": task}))
                self.write("cancel", "面试取消了。", user)
                self.assertEqual(self.ask("query", user=user), (NO_RECORD, []))
                with closing(sqlite3.connect(self.db)) as db:
                    self.assertEqual(db.execute("SELECT cancelled FROM companion_tasks WHERE user_id=?",
                                                (user,)).fetchone(), (1,))

    def test_retirement_invalidates_in_flight_and_cached_evidence_only_for_its_owner(self):
        fact, = self.write("seed", "我明天面试")["extracted_memories"]
        self.write("seed", "我明天面试", "b")
        self.assertEqual(self.ask("query")[0], "我明天面试")
        self.write("stop", "别再提面试了。")
        self.assertEqual(self.ask("query", retry=True), (SAFE_REPLY, []))
        self.assertEqual(self.ask("again"), (NO_RECORD, []))
        self.assertEqual(self.ask("query", user="b")[0], "我明天面试")
        state = AgentState(user_id="a", turn_id="query", user_input="我明天有什么安排？")
        with self.assertRaises(DataConflict):
            verify_snapshot(self.db, state, [fact])

    def test_an_opt_out_can_end_in_a_polite_tag_or_precede_a_question(self):
        for text in ("别再提面试了。可以聊点别的吗？", "请不要再提面试了，好吗？",
                     "别再提面试了，可以吗？", "以后别再提面试了行吗？", "不要再提面试好吗？"):
            with self.subTest(text=text):
                self.write("seed", "我明天面试", text)
                plan = ResponsePlan(intent="闲聊", steps=["倾听"], tone="平和")
                for turn, message in (("stop", text), ("later", "我又来啦。")):
                    model = ScriptedModel(messages=iter([
                        structured("ResponsePlan", plan.model_dump()),
                        structured("MemoryProposal", {"facts": [], "lookup_terms": []}),
                        "好的。", structured("DraftAssessment", {"base_score": 95, "max_characters": None,
                                                              "comments": "核对"}),
                    ]))
                    with redirect_stdout(io.StringIO()):
                        reply = run_turn(self.graph, PlannerContext(model, self.db, today=self.today),
                                         TurnInput(user_id=text, turn_id=turn, user_input=message), False)
                    self.assertEqual(reply, "好的。")
                with closing(sqlite3.connect(self.db)) as db:
                    self.assertEqual(db.execute("SELECT cancelled,delivered_turn FROM companion_tasks WHERE user_id=?",
                                                (text,)).fetchone(), (1, None))

    def test_questions_negation_other_speakers_and_unrelated_changes_do_not_retire_a_plan(self):
        for message in ("面试取消了吗？", "面试取消了？", "面试没有取消。", "我朋友的面试取消了。",
                        "如果面试取消了，我就休息。", "她说“面试取消了”。", "今天的面试取消了。",
                        "我去面试。演出取消了。", "我不想取消面试。", "面试取消了，是真的吗？",
                        "别再提面试了？", "不要再提面试了吗？", "她说“别再提面试了”。好吗？"):
            with self.subTest(message=message):
                self.write("seed", "我明天面试", message)
                self.write("reply", message, message)
                with closing(sqlite3.connect(self.db)) as db:
                    self.assertEqual(db.execute("SELECT cancelled FROM companion_tasks WHERE user_id=?",
                                                (message,)).fetchone(), (0,))

    def test_repeated_text_cannot_create_a_receipt_that_is_already_invalid(self):
        for stop in ("面试取消了。", "别再提面试了。"):
            with self.subTest(stop=stop):
                self.write("first", "我明天面试", stop)
                self.write("stop", stop, stop)
                # Same date and subject. An unrelated new task must still be saved.
                text = "我明天面试。我后天演出。我后天演出。"
                update = self.write("repeat", text, stop)
                self.assertEqual([fact.value for fact in update["extracted_memories"]], ["我后天演出"])
                self.assertEqual(self.write("repeat", text, stop), update)
                state = AgentState(user_id=stop, turn_id="repeat", user_input=text)
                verify_snapshot(self.db, state, update["extracted_memories"])
                with closing(sqlite3.connect(self.db)) as db:
                    rows = db.execute("SELECT f.source_turn_id,t.cancelled FROM companion_tasks t "
                                      "JOIN memory_facts f USING(user_id,key) WHERE t.user_id=? ORDER BY t.due_on",
                                      (stop,)).fetchall()
                self.assertEqual(rows, [("first", 1), ("repeat", 0)])

    def test_confirmation_questions_are_distinct_from_seeking_support_after_a_change(self):
        for i, (message, retired) in enumerate((
            ("面试取消了。我该怎么办？", 1), ("面试取消了，你能陪我聊会儿吗？", 1),
            ("别再提面试了，可以聊聊别的吗？", 1), ("面试取消了，真的假的", 0),
            ("面试取消了，真的么", 0), ("面试取消了。你确定吗？", 0),
            ("面试取消了，不过后来又恢复了。", 0),
            ("面试取消了，还是延期了？", 0), ("面试取消了，我没听错吧？", 0),
            ("面试取消了，但我还不确定。", 0), ("面试取消了，这消息属实吗？", 0),
            ("面试取消了，是不是？", 0), ("面试取消了，我想聊聊，可以吗？", 1),
            ("面试取消了，我真的很失落。", 1), ("面试取消了，我还是很难过。", 1),
            ("面试取消了，我该怎么恢复心情？", 1), ("面试取消了，下一步怎么办？", 1),
            ("面试取消了，答辩没有取消。", 1), ("面试取消了，开会照常进行。", 1),
            ("面试取消了，不，刚发现是谣言。", 0), ("面试取消了，面试后来恢复了。", 0),
        )):
            with self.subTest(message=message):
                user = str(i)
                self.write("plan", "我明天面试", user)
                self.write("change", message, user)
                with closing(sqlite3.connect(self.db)) as db:
                    self.assertEqual(db.execute("SELECT cancelled FROM companion_tasks WHERE user_id=?",
                                                (user,)).fetchone(), (retired,))

    def test_retirement_matches_the_scheduled_activity_including_model_proposals(self):
        for i, (plan, change, retired) in enumerate((
            ("我明天去复诊", "明天的复诊取消了。", 1),
            ("我明天要参加陶艺课", "以后别再提陶艺课了。", 1),
            ("我明天去复诊", "我妹妹的复诊取消了。", 0),
            ("我明天去复诊", "后天复诊取消了。", 0),
            ("我明天准备面试材料", "面试取消了。", 0),
            ("我明天要开会", "明天的会取消了。", 1),
            ("我明天要开会", "会议取消了。", 1),
            ("我的面试是明天", "面试取消了。", 1),
            ("我的面试安排在明天", "明天的面试取消了。", 1),
            ("我的毕业答辩在后天", "后天的毕业答辩取消了。", 1),
            ("我的毕业答辩在后天", "明天的毕业答辩取消了。", 0),
            ("我明天考英语", "英语考试取消了。", 1),
            ("我今天有一场英语考试", "我今天考完英语了。", 1),
            ("我明天考英语", "数学考试取消了。", 0),
        )):
            with self.subTest(plan=plan, change=change):
                user = str(i)
                proposal = structured("MemoryProposal", {"facts": [], "lookup_terms": [], "important_tasks": [plan]})
                runtime = Runtime(context=PlannerContext(ScriptedModel(messages=iter([proposal])), self.db,
                                                         today=self.today))
                memory_node(AgentState(user_id=user, turn_id="plan", user_input=plan, plan=self.plan), runtime)
                self.write("change", change, user)
                with closing(sqlite3.connect(self.db)) as db:
                    self.assertEqual(db.execute("SELECT cancelled FROM companion_tasks WHERE user_id=?",
                                                (user,)).fetchall(), [(retired,)])

    def test_a_later_statement_can_retire_a_task_without_treating_quotes_as_consent(self):
        for i, (text, retired) in enumerate((
            ("谢谢你，请别再提面试了。", True),
            ("你还在吗？以后别再提明天的面试了。", True),
            ("明天08:00提醒我交表。我的面试取消了。", True),
            ("我想聊别的，面试取消了，我该怎么办？", True),
            ("谢谢，能不能以后别再提面试了？", True),
            ("帮我翻译一下，面试取消了。", False),
            ("我妈说了，面试取消了。", False),
            ("她说面试很难。以后别再提面试了。", True),
            ("同事说，别再提面试了。", False),
            ("我听说，面试取消了。", False),
            ("她写道：“我累了。以后别再提面试了。”", False),
            ("我在写故事。假如明天下雨，面试取消了。", False),
            ("明天八点提醒我，取消面试。", False),
            ("有新消息，面试取消了，是真的吗？", False),
            ("我很担心，面试取消了，还是延期了？", False),
            ("好吧。面试取消了，不过又恢复了。", False),
            ("谢谢你，别再提后天的面试了。", False),
        )):
            with self.subTest(text=text):
                user = f"clause-{i}"
                self.write("seed", "我明天面试。", user)
                self.write("update", text, user)
                self.write("update", text, user)
                state = AgentState(user_id=user, turn_id="later", user_input="早上好")
                pending = pending_care(self.db, state, date(2026, 12, 9))
                self.assertEqual(pending is None, retired)
                with closing(sqlite3.connect(self.db)) as db:
                    rows = db.execute("SELECT cancelled FROM companion_tasks WHERE user_id=?", (user,)).fetchall()
                self.assertEqual(rows, [(int(retired),)])

    def test_stop_also_covers_the_same_write_and_retains_an_independent_plan(self):
        for i, end in enumerate(("别再提面试了。", "但以后请不要再提面试了。", "面试取消了。")):
            with self.subTest(end=end):
                user = f"plan-{i}"
                result = self.write("one", "我明天面试，我明天开会。" + end, user)
                self.assertEqual([row.value for row in result["extracted_memories"]], ["我明天开会"])
                state = AgentState(user_id=user, turn_id="later", user_input="你好")
                self.assertEqual(pending_care(self.db, state, self.today).quote, "我明天开会")
        # Completing an earlier event must not retire a later plan in the same turn.
        result = self.write("new", "我今天面试完了。明天我还要面试。")
        self.assertEqual([r.value for r in result["extracted_memories"]], ["明天我还要面试"])

    def test_reporting_words_in_the_activity_name_are_not_a_speaker_change(self):
        self.write("seed", "我明天参加翻译考试。")
        self.write("stop", "别再提翻译考试了。")
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("SELECT cancelled FROM companion_tasks").fetchall(), [(1,)])

    def test_topic_boundary_silences_the_explicit_category_only_for_this_user(self):
        self.write("one", "我明天面试。")
        self.write("two", "我后天面试。")
        self.write("other", "我明天面试。", "b")
        self.write("stop", "谢谢你。以后别再提面试了。")
        with closing(sqlite3.connect(self.db)) as db:
            rows = db.execute("SELECT user_id, sum(cancelled) FROM companion_tasks GROUP BY user_id ORDER BY user_id")
            self.assertEqual(rows.fetchall(), [("a", 2), ("b", 0)])

    def test_date_targets_only_the_intended_appointment(self):
        self.write("one", "我明天面试")
        self.write("two", "我后天面试")
        self.write("unclear", "面试取消了。")
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("SELECT sum(cancelled) FROM companion_tasks").fetchone(), (0,))
        self.write("clear", "明天的面试取消了。")
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("SELECT due_on, cancelled FROM companion_tasks ORDER BY due_on").fetchall(),
                             [("2026-12-09", 1), ("2026-12-10", 0)])
        _, records = self.ask("query")
        self.assertEqual([r["value"] for r in records[0]], ["我后天面试"])

    def test_completed_exam_names_the_course_instead_of_retiring_both_exams(self):
        self.write("one", "我今天考高数")
        self.write("two", "我今天考英语")
        self.write("done", "我已经考完高数了。")
        with closing(sqlite3.connect(self.db)) as db:
            rows = db.execute("SELECT f.value, t.cancelled FROM companion_tasks t "
                              "JOIN memory_facts f USING(user_id,key)").fetchall()
        self.assertEqual(dict(rows), {"我今天考高数": 1, "我今天考英语": 0})

    def test_completion_and_following_feelings_do_not_create_a_replacement_task(self):
        for message in ("我今天面试完了。", "今天的面试已经结束了。", "我的面试取消了，有点失落。",
                        "别再提面试了。换个话题吧。"):
            with self.subTest(message=message):
                self.write("seed", "我今天面试", message)
                self.write("update", message, message)
                with closing(sqlite3.connect(self.db)) as db:
                    rows = db.execute("SELECT cancelled FROM companion_tasks WHERE user_id=?", (message,)).fetchall()
                self.assertEqual(rows, [(1,)])
