"""Checking each argument somewhere in the whole message can combine unrelated requests."""
import io
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path

from core.graph import PlannerContext, build_graph
from core.grounding import check_claims
from core.local_tools import execute_mock, requested_tools
from core.schema import AgentState, DataConflict, MemoryEntity, TurnInput
from main import run_turn
from test_critic_routes import ScriptedModel, structured


class ReminderScopeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "memory.sqlite3"

    def run_request(self, text, when, task):
        model = ScriptedModel(messages=iter([
            structured("ResponsePlan", {"intent": "提醒", "tone": "自然", "steps": ["确认"]}),
            structured("MemoryProposal", {"facts": [], "lookup_terms": []}),
            structured("set_reminder", {"time": when, "task": task}),
        ]))
        turn = TurnInput(user_id="a", turn_id="request", user_input=text)
        with redirect_stdout(io.StringIO()):
            reply = run_turn(build_graph(), PlannerContext(model, self.db), turn, False)
        return reply, model.requests

    def test_a_clock_in_an_unrelated_fact_cannot_prove_an_action(self):
        preference = MemoryEntity(key="reply_length", source_turn_id="prior",
                                  value="以后早上08:00之前回复最多五十个字")
        for text in ("好的，我已帮你设置明天08:00的提醒，记得带伞哦。",
                     "我已经为你设好了下周五早上08:00带门卡的提醒。",
                     "已设置好明天早上出门前的提醒。",
                     "这件事我知道了。已为你设置了明天上午08:00的提醒。"):
            with self.subTest(text=text):
                self.assertIn("set_reminder", check_claims([], text, [preference], set()))
                self.assertIn("set_reminder", check_claims([], text, [preference], {"play_music"}))
        for text in ("我没有设置明天08:00的提醒。", "你可以设置明天08:00的提醒。",
                     "你可以回复：“好的，我已帮你设置明天08:00的提醒。”",
                     "我已帮你设置明天08:00的提醒吗？", "如果我已帮你设置明天08:00的提醒，就能查到。"):
            with self.subTest(text=text):
                self.assertEqual(check_claims([], text, [preference], set()), [])
        self.assertEqual(check_claims([], "已模拟设置提醒：08:00，带伞。", [preference], {"set_reminder"}), [])

    def test_time_questions_and_examples_do_not_request_a_new_reminder(self):
        for text in ("能提醒我明天的面试是几点吗？", "提醒我一下后天的比赛是什么时候？",
                     "同学说：“明天08:00提醒我带伞。”我该怎么回？", "如果明天提醒我带伞就好了。",
                     "我没让你明天08:00提醒我带卡。", "08:00提醒我带卡。算了，不用提醒了。"):
            with self.subTest(text=text):
                self.assertEqual(requested_tools(text), [])
        for text in ("能明天08:00提醒我带伞吗？", "明天08:00，提醒我带伞。", "请帮我设置一个明天早上九点散步的提醒。"):
            with self.subTest(text=text):
                self.assertEqual(requested_tools(text), ["set_reminder"])

    def test_later_withdrawal_revokes_only_the_earlier_request_in_this_turn(self):
        request = "请在08:00提醒我带门卡。"
        for tail in ("还是不要提醒我了。", "请不用再提醒我。", "撤销刚才的提醒。", "算了吧。", "不用设置这个提醒了。"):
            with self.subTest(tail=tail):
                text = request + tail
                self.assertEqual(requested_tools(text), [])
                turn = AgentState(user_id="a", turn_id="withdraw", user_input=text)
                with self.assertRaises(DataConflict):
                    execute_mock(self.db, turn, "set_reminder", {"time": "08:00", "task": "带门卡"})
                self.assertFalse(self.db.exists())

        for tail in ("不要再提考试了。", "不要取消这个提醒。", "小林说“撤销刚才的提醒”。", "如果取消提醒会怎样？"):
            with self.subTest(tail=tail):
                self.assertEqual(requested_tools(request + tail), ["set_reminder"])

    def test_standalone_withdrawal_is_local_but_extra_requests_still_get_replies(self):
        for text in ("请在08:00提醒我拿水杯。还是不要提醒我了。", "明天08:00提醒我带伞，撤销刚才的提醒。"):
            reply, calls = self.run_request(text, "08:00", "带伞")
            self.assertEqual(calls, [])
            self.assertFalse(self.db.exists())
            self.assertEqual(reply, "好的，本次不设置提醒。")
        model = ScriptedModel(messages=iter([
            structured("ResponsePlan", {"intent": "倾听", "tone": "自然", "steps": ["倾听"]}),
            structured("MemoryProposal", {"facts": [], "lookup_terms": []}),
            "我在听。",
            structured("DraftAssessment", {"base_score": 90, "max_characters": None, "comments": "通过"}),
        ]))
        turn = TurnInput(user_id="a", turn_id="more", user_input="明天08:00提醒我带伞。撤销刚才的提醒。我有点难受，想聊聊。")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(run_turn(build_graph(), PlannerContext(model, self.db), turn, False), "我在听。")
        self.assertEqual(len(model.requests), 4)

    def test_after_a_withdrawal_only_the_replacement_can_be_approved(self):
        text = "请在08:00提醒我带伞。不要提醒了，改成在09:00提醒我带水。"
        reply, calls = self.run_request(text, "09:00", "带水")
        self.assertEqual(reply, "已模拟设置提醒：09:00，带水。")
        self.assertNotIn("带伞", str(calls[-1]))
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM companion_tools").fetchone(), (1,))

    def test_only_one_positive_request_reaches_the_tool_model(self):
        text = "别在08:00提醒我带伞，请在09:30提醒我带电脑。"
        reply, calls = self.run_request(text, "09:30", "带电脑")
        self.assertEqual(reply, "已模拟设置提醒：09:30，带电脑。")
        self.assertEqual(len(calls), 3)
        self.assertIn("09:30", str(calls[-1]))
        self.assertNotIn("带伞", str(calls[-1]))
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM companion_tools").fetchone(), (1,))

    def test_invalid_or_cross_clause_calls_cannot_commit(self):
        self.run_request("08:00提醒我带卡。", "08:00", "带卡")
        text = "别在08:00提醒我带伞，请在09:30提醒我带电脑。"
        for i, (prompt, when, task) in enumerate((
            (text, "08:00", "带伞"), (text, "09:30", "带伞"), (text, "08:00", "带电脑"),
            ("同事说“08:00提醒我买书”，09:30提醒我带电脑。", "08:00", "买书"),
            ("18:00提醒我带门卡。", "8:00", "带门卡"),
            ("明天08:00提醒我带门卡。", "08:00", "带门卡"),
            ("明天上午九点半提醒我出门。", "明天上午九点", "出门"),
            ("明天上午九点半提醒我出门。", "明天", "出门"),
            ("明天上午九点半提醒我出门。", "明天上午九点半", "九点"),
            ("明天25:75提醒我带门卡。", "明天", "带门卡"),
            ("2027-02-29 08:00提醒我交材料。", "2027-02-29 08:00", "交材料"),
            ("08:00提醒我带书，09:00提醒我带伞。", "09:00", "带书"),
        )):
            with self.subTest(prompt=prompt, when=when, task=task):
                turn = AgentState(user_id="a", turn_id=str(i), user_input=prompt)
                with self.assertRaises(DataConflict):
                    execute_mock(self.db, turn, "set_reminder", {"time": when, "task": task})
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("SELECT turn_id FROM companion_tools").fetchall(), [("request",)])

    def test_a_substring_can_reverse_the_reminder(self):
        for i, (text, when, task) in enumerate((
            ("请在08:00提醒我不买零食。", "08:00", "买零食"),
            ("明天08:00，提醒我停止自动续费。", "明天08:00", "自动续费"),
            ("提醒我明天08:00暂停发货。", "明天08:00", "发货"),
            ("提醒我明天08:00不买零食。", "明天08:00不", "买零食"),
            ("提醒我暂停明天08:00发货。", "暂停明天08:00", "发货"),
            ("请帮我设置一个明天早上九点暂停发货的提醒。", "明天早上九点", "发货"),
            ("请在08:00提醒我带门卡。", "08:00", "提醒"),
        )):
            with self.subTest(text=text):
                self.db = self.db.with_name(f"partial-{i}.db")
                reply, calls = self.run_request(text, when, task)
                self.assertEqual(len(calls), 3)
                with closing(sqlite3.connect(self.db)) as db:
                    self.assertEqual(db.execute("SELECT count(*) FROM companion_tools").fetchone(), (0,))
                self.assertNotIn("已模拟设置", reply)

    def test_keep_the_full_task_including_negative_words(self):
        for i, (text, when, task) in enumerate((
            ("08:00提醒我不买零食。", "08:00", "不买零食"),
            ("明天08:00，提醒我停止自动续费。", "明天08:00", "停止自动续费"),
            ("提醒我明天08:00暂停发货。", "明天08:00", "暂停发货"),
            ("请帮我设置一个明天早上九点暂停发货的提醒。", "明天早上九点", "暂停发货"),
            ("能明天08:00提醒我带伞吗？", "明天08:00", "带伞"),
            ("请提醒我在下周三早上九点带伞。", "下周三早上九点", "带伞"),
            ("请提醒我一下明天早上八点带伞。", "明天早上八点", "带伞"),
            ("明天08:00提醒我带伞可以吗？", "明天08:00", "带伞"),
        )):
            with self.subTest(text=text):
                self.db = self.db.with_name(f"complete-{i}.db")
                reply, _ = self.run_request(text, when, task)
                self.assertEqual(reply, f"已模拟设置提醒：{when}，{task}。")

    def test_bad_clocks_and_dates_do_not_trigger_tool_selection(self):
        for i, when in enumerate(("25:75", "08：60", "2027-02-29 08:00", "08:00或09:00")):
            with self.subTest(when=when):
                self.db = self.db.with_name(f"invalid-{i}.db")
                reply, calls = self.run_request(f"{when}提醒我带门卡。", when, "带门卡")
                self.assertEqual(len(calls), 2)
                self.assertIn("请确认", reply)
                self.assertNotIn("已模拟设置", reply)
                with closing(sqlite3.connect(self.db)) as db:
                    self.assertEqual(db.execute("SELECT count(*) FROM companion_tools").fetchone(), (0,))

    def test_valid_leap_day_and_adjacent_time_are_preserved(self):
        for i, (prompt, when) in enumerate((("请在2028-02-29 08:00提醒我带卡。", "2028-02-29 08:00"),
                                           ("明天08:00，提醒我带卡。", "明天08:00"),
                                           ("明天上午九点半提醒我带卡。", "明天上午九点半"))):
            with self.subTest(prompt=prompt):
                self.db = self.db.with_name(f"valid-{i}.db")
                reply, _ = self.run_request(prompt, when, "带卡")
                self.assertEqual(reply, f"已模拟设置提醒：{when}，带卡。")
