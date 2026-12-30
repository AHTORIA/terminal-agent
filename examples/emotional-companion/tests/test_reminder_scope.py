"""Checking each argument somewhere in the whole message can combine unrelated requests."""
import io
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from datetime import date
from pathlib import Path

from core.graph import PlannerContext, build_graph
from core.grounding import check_claims
from core.local_tools import execute_mock, requested_tools
from core.memory import process_memory_turn
from core.schema import AgentState, DataConflict, MemoryEntity, ResponsePlan, TurnInput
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

    def test_a_tool_instruction_is_not_a_personal_plan_or_a_second_check_in(self):
        for i, (text, value) in enumerate((
            ("明天八点提醒我去面试。", "明天八点提醒我去面试"),
            ("帮我设个提醒，明天八点去面试。", "明天八点去面试"),
            ("明天八点，提醒我去面试。", "明天八点"),
            ("明天八点提醒我去面试，改到九点。", "改到九点"),
            ("明天八点提醒我去面试，不对，改到09:00。", "改到09:00"),
            ("别在明天八点提醒我交作业。", "明天八点"),
            ("08:00提醒我拿水杯。09:00提醒我交表。请撤销08:00的提醒。", "请撤销08:00的提醒"),
            ("取消刚才的提醒。", "取消刚才的提醒"),
            ("请撤销明天九点交报告的提醒。", "明天九点交报告"),
            ("她说，明天八点提醒我去面试。", "面试"),
        )):
            with self.subTest(text=text):
                model = ScriptedModel(messages=iter([structured("MemoryProposal", {
                    "facts": [{"key": "plan", "value": value}, {"key": "pet", "value": "小花"}],
                    "important_tasks": ["去面试"], "lookup_terms": [],
                })]))
                state = AgentState(user_id="a", turn_id=str(i), user_input=text + "我的猫叫小花。我后天要开会。",
                                   plan=ResponsePlan(intent="日程", tone="自然", steps=["检查"]))
                db_path = self.db.with_name(f"plan-{i}.db")
                process_memory_turn(state, model, db_path, date(2026, 6, 2))
                with closing(sqlite3.connect(db_path)) as db:
                    self.assertEqual(sorted(row[0] for row in db.execute("SELECT value FROM memory_facts")),
                                     ["小花", "我后天要开会"])
                    self.assertEqual(db.execute("SELECT due_on FROM companion_tasks").fetchall(), [("2026-06-04",)])

    def test_source_time_can_only_support_the_same_time_inside_proposed_wording(self):
        for text in ("同学说：“明早08:00提醒我开会。”我怎么回？",
                     "同事说，明早08:00提醒我开会。我该怎么答？"):
            with self.subTest(text=text):
                draft = "可以这样回：“收到，我明早08:00联系你。”"
                self.assertEqual(check_claims([], draft, [], set(), wording_source=text), [])
                addressed = "可以回复对方：“我先看看明早08:00是否方便。”"
                self.assertEqual(check_claims([], addressed, [], set(), wording_source=text), [])
                for bad in ("明早08:00开会。", "可以这样回：“我后天08:00联系你。”",
                            "可以这样回：“明早09:00见。”", "可以这样回：“08:00见。”",
                            draft + "我已设置提醒。", draft + " 明早08:00小心。"):
                    self.assertTrue(check_claims([], bad, [], set(), wording_source=text), bad)
                for other in ("明早08:00是我的偏好。", "明早08:00提醒我买东西。",
                              "同学说，明早08:00提醒我开会。是几点？"):
                    self.assertTrue(check_claims([], draft, [], set(), wording_source=other))

    def test_quoted_request_is_available_for_writing_without_becoming_a_receipt(self):
        text = "同事说，明天八点提醒我去拿书。我该怎么答？"
        draft = "你可以回复：“我先看看明天八点是否方便。”"
        model = ScriptedModel(messages=iter([
            structured("ResponsePlan", {"intent": "设置提醒", "tone": "自然", "steps": ["已帮你设置提醒"]}),
            structured("MemoryProposal", {"facts": [], "lookup_terms": []}),
            draft,
            structured("DraftAssessment", {"base_score": 95, "max_characters": None, "comments": "通过"}),
        ]))
        turn = TurnInput(user_id="u", turn_id="wording", user_input=text)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(run_turn(build_graph(), PlannerContext(model, self.db), turn, False), draft)
        self.assertNotIn("已帮你设置提醒", str(model.requests[2]))
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM companion_tools").fetchone(), (0,))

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

    def test_only_a_direct_request_can_authorize_the_action(self):
        for text in ("她昨天08:00提醒我买票。", "小安说明天08:00提醒我买票。",
                     "同事说，明天八点提醒我打卡。", "你昨天九点提醒我做什么来着？",
                     "明天八点提醒我买牛奶了吗？", "同学发来：明天08:00提醒我带伞。我要怎么答？",
                     "请不要在08:00提醒我带卡。", "请在08:00提醒我拿笔，算了不用了。",
                     "我昨天在听歌。", "同事说，明天八点，提醒我交报告。", "她说她喜欢听音乐。",
                     "明天九点提醒我们交费。", "早上八点提醒我喝水，然后不用提醒了。"):
            with self.subTest(text=text):
                self.assertEqual(requested_tools(text), [])
        for text in ("明天08:00提醒我听音乐。", "请提醒我明晚听首歌。"):
            self.assertEqual(requested_tools(text), ["set_reminder"])
        self.assertEqual(requested_tools("08:00提醒我拿笔，再放首歌。"), ["set_reminder", "play_music"])

    def test_ownership_and_recall_must_be_resolved_before_tool_selection(self):
        for text in ("提醒我一下明天下午的会议在哪？", "明天八点提醒我起床的任务还在吗？",
                     "小周问，明天八点提醒我买咖啡可以吗？", "同事说过，明天八点提醒我买咖啡。",
                     "明天八点提醒我同事签到。", "明天八点提醒我妈妈喝水。",
                     "小李让我转达，明天八点提醒我交单。", "朋友说过，播放音乐。"):
            with self.subTest(text=text):
                self.assertEqual(requested_tools(text), [])
        self.assertEqual(requested_tools("明天八点提醒我给同事打电话。"), ["set_reminder"])
        self.assertEqual(requested_tools("请放首歌给我听。"), ["play_music"])
        self.assertEqual(requested_tools("请放首歌，算了别放了。"), [])

    def test_empty_task_and_cancelled_music_never_reach_a_tool(self):
        for i, suffix in enumerate(("一下", "吧", "一下好吗", "记得", "谢谢")):
            with self.subTest(suffix=suffix):
                self.db = self.db.with_name(f"missing-{i}.db")
                reply, calls = self.run_request("明天08:00提醒我" + suffix + "。", "明天08:00", suffix)
                self.assertEqual(len(calls), 2)
                self.assertIn("请确认", reply)
        for suffix in ("算了", "算了不用了", "不用了"):
            self.assertEqual(requested_tools("请放首歌，" + suffix), [])
        self.assertEqual(requested_tools("请放首歌。08:00提醒我拿笔，不用提醒了。"), ["play_music"])
        self.assertEqual(requested_tools("08:00提醒我拿笔。请放首歌，别放了。"), ["set_reminder"])

    def test_correction_replaces_one_request_or_stops_execution(self):
        text = "08:00提醒我拿水杯，改为09:00提醒我交单。"
        reply, calls = self.run_request(text, "09:00", "交单")
        self.assertEqual(reply, "已模拟设置提醒：09:00，交单。")
        self.assertNotIn("拿水杯", str(calls[-1]))
        for i, tail in enumerate(("还是改到09:00吧。", "不对，是09:00。", "不，09:00。",
                                  "算了改拿别的。", "其实不用了。")):
            with self.subTest(tail=tail):
                state = AgentState(user_id="a", turn_id=f"old{i}", user_input="08:00提醒我拿水杯，" + tail)
                with self.assertRaises(DataConflict):
                    execute_mock(self.db, state, "set_reminder", {"time": "08:00", "task": "拿水杯"})
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM companion_tools").fetchone(), (1,))

    def test_negative_words_within_the_task_are_preserved(self):
        for i, task in enumerate(("别忘了带伞", "取消订阅", "不要买咖啡", "给别人回电话", "听音乐")):
            with self.subTest(task=task):
                self.db = self.db.with_name(f"task-{i}.db")
                text = f"请在明天08:00提醒我{task}。"
                self.assertEqual(requested_tools(text), ["set_reminder"])
                reply, calls = self.run_request(text, "明天08:00", task)
                self.assertEqual(len(calls), 3)
                self.assertEqual(reply, f"已模拟设置提醒：明天08:00，{task}。")

    def test_declared_time_matches_the_whole_time_span(self):
        for i, (text, when, task) in enumerate((
            ("下周三09:00提醒我写周报。", "周三09:00", "写周报"),
            ("明早08:00提醒我取书。", "08:00", "取书"),
            ("明天08:00提醒我不要买咖啡。", "明天08:00", "买咖啡"),
            ("帮我设个提醒明天九点停止续费。", "明天九点", "续费"),
            ("08:00提醒我买花，不对，改到09:00。", "08:00", "买花"),
        )):
            with self.subTest(text=text):
                state = AgentState(user_id="a", turn_id=str(i), user_input=text)
                with self.assertRaises(DataConflict):
                    execute_mock(self.db, state, "set_reminder", {"time": when, "task": task})
        self.assertFalse(self.db.exists())

    def test_ask_before_selecting_a_tool_for_invalid_or_changed_times(self):
        for i, text in enumerate(("25点提醒我带笔。", "上午9点65分提醒我取票。", "明天或后天提醒我拿书。",
                                  "08:00提醒我买花，不对，改到09:00。")):
            with self.subTest(text=text):
                self.db = self.db.with_name(f"ask-{i}.db")
                reply, calls = self.run_request(text, "08:00", "买花")
                self.assertEqual(len(calls), 2)
                self.assertIn("请确认", reply)

    def test_clock_inside_task_and_separate_reminder_body(self):
        for i, (text, when, task) in enumerate((
            ("请在08:00提醒我赶09:00的车。", "08:00", "赶09:00的车"),
            ("你能不能半小时后提醒我喝水？", "半小时后", "喝水"),
            ("明天上午8点30请提醒我开会。", "明天上午8点30", "开会"),
            ("请在早上八点提醒我核对航班是几点。", "早上八点", "核对航班是几点"),
            ("帮我设个提醒，明早08:00提交报告。", "明早08:00", "提交报告"),
            ("请在下周三09:00提醒我写周报。", "下周三09:00", "写周报"),
        )):
            with self.subTest(text=text):
                self.db = self.db.with_name(f"whole-{i}.db")
                reply, _ = self.run_request(text, when, task)
                self.assertEqual(reply, f"已模拟设置提醒：{when}，{task}。")

    def test_a_negative_report_or_a_quoted_reply_does_not_claim_execution(self):
        for text in ("我没有为你设置提醒。", "如果我已设置提醒，就能查到。", "对方说“我已经设置提醒了”。",
                     "对方告诉我，已经帮你设置了提醒。", "我已经无法设置提醒。", "已经设置不了提醒了。",
                     "如果已完成第一步，设置好提醒就行。", "设置好了提醒再来告诉我。",
                     "你已经设置好提醒了吗？", "你可以这样回：“我已经设置好提醒了。”"):
            with self.subTest(text=text):
                self.assertEqual(check_claims([], text, [], set()), [])
        for text in ("提醒已设置。", "提醒已为你安排好了。", "我帮你设置好提醒了。",
                     "我已经为你创建了提醒。", "已添加提醒。", "好的我已帮你设定好提醒。",
                     "我刚才已经为您创建了出门的提醒。", "已成功设置提醒。", "提醒设置成功。",
                     "我把提醒设好了。", "我已确认时间并设好了提醒。"):
            with self.subTest(text=text):
                self.assertIn("set_reminder", check_claims([], text, [], set()))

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
        for tail in ("还是不要提醒我了。", "请不用再提醒我。", "撤销刚才的提醒。", "算了吧。", "不用设置这个提醒了。",
                     "先不用提醒了。", "请暂时不要再提醒我了。", "现在先别提醒我了。"):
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

    def test_direct_requests_keep_their_polite_modifiers_and_do_not_include_recall(self):
        for text in ("记得在08:00提醒我开会。", "你明天8点提醒我带门卡。", "今天八点记得提醒我开会。",
                     "我想设个提醒，明天八点吃饭。", "帮忙明天九点提醒我约车。"):
            with self.subTest(text=text):
                self.assertEqual(requested_tools(text), ["set_reminder"])
        reply, _ = self.run_request("今天八点记得提醒我开会。", "今天八点", "开会")
        self.assertEqual(reply, "已模拟设置提醒：今天八点，开会。")
        for text in ("现在请帮我播放音乐。", "放首歌听听吧。", "想听点舒缓的音乐。", "来一首歌。", "有点累我想听首歌。"):
            self.assertEqual(requested_tools(text), ["play_music"], text)
        for text in ("你能提醒我明天的考试时间吗？", "提醒我明天会不会下雨？",
                     "你明天八点提醒我准备的东西是什么？", "记得我喜欢听歌。", "你听歌吗？",
                     "你上次提醒我明天喝水了吗？", "昨天我想听首歌。", "谁说我想听首歌？",
                     "她知道我想听歌。", "他以为我想听歌。", "同事猜我想听首歌。"):
            self.assertEqual(requested_tools(text), [], text)

    def test_targeted_withdrawal_must_match_the_same_slot(self):
        start = "请在08:00提醒我拿水杯。"
        for suffix in ("请不要在08:00提醒我拿水杯。", "08:00别提醒我拿水杯。", "还是不要在8:00提醒我了。",
                       "请撤销08:00的提醒。", "不要提醒我拿水杯。", "别提醒我这件事了。"):
            with self.subTest(suffix=suffix):
                text = start + suffix
                self.assertEqual(requested_tools(text), [])
                reply, calls = self.run_request(text, "08:00", "拿水杯")
                self.assertEqual((reply, calls), ("好的，本次不设置提醒。", []))
                self.assertFalse(self.db.exists())

        for suffix in ("别在18:00提醒我拿水杯。", "别在08:00提醒我拿水。", "取消明天08:00的提醒。",
                       "别提醒我缴费。", "她说，别在08:00提醒我拿水杯。", "不要取消08:00的提醒。"):
            with self.subTest(suffix=suffix):
                self.assertEqual(requested_tools(start + suffix), ["set_reminder"])

        text = start + "09:00提醒我交表。请撤销08:00的提醒。"
        reply, calls = self.run_request(text, "09:00", "交表")
        self.assertEqual(reply, "已模拟设置提醒：09:00，交表。")
        self.assertNotIn("拿水杯", str(calls[-1]))

    def test_withdrawal_can_omit_the_day_or_clock_but_not_change_it(self):
        for i, (when, target, other) in enumerate((
            ("明天08:00", "8:00", "18:00"),
            ("明天08:00", "八点", "八点半"),
            ("后天八点半", "08:30", "八点"),
            ("周二早上七点半", "早上七点半", "晚上七点半"),
            ("明晚八点", "20:00", "08:00"),
            ("明晚八点", "明天晚上八点", "明天早上八点"),
            ("周一下午三点", "15:00", "03:00"),
            ("周一下午三点", "三点", "下午三点半"),
            ("08:00", "早上八点", "晚上八点"),
            ("后天下午三点", "后天", "明天"),
            ("2028-02-29 20:15", "20：15", "2028-03-01 20:15"),
            ("明天上午09:05", "上午", "下午"),
            ("下周一09:00", "下周一", "周一"),
            ("半小时后", "半小时后", "一小时后"),
        )):
            with self.subTest(when=when, target=target):
                self.db = self.db.with_name(f"slot-{i}.db")
                start = f"请在{when}提醒我取件。"
                for tail in (f"取消{target}的提醒。", f"别在{target}提醒我取件。"):
                    reply, calls = self.run_request(start + tail, when, "取件")
                    self.assertEqual((reply, calls), ("好的，本次不设置提醒。", []))
                    self.assertFalse(self.db.exists())
                for tail in (f"取消{other}的提醒。", f"别在{target}提醒我交表。", f"她说，取消{target}的提醒。"):
                    self.assertEqual(requested_tools(start + tail), ["set_reminder"])

    def test_withdrawals_use_the_same_scope_in_local_and_tool_paths(self):
        start = "明天08:00提醒我取件。"
        for tail in ("算了不用提醒了。", "不要再设置了。", "撤销八点的提醒吧。", "别在08:00提醒我这件事了。",
                     "明天08:00的提醒取消吧。", "我不想被提醒了。"):
            with self.subTest(tail=tail):
                self.assertEqual(requested_tools(start + tail), [])
                reply, calls = self.run_request(start + tail, "明天08:00", "取件")
                self.assertEqual((reply, calls), ("好的，本次不设置提醒。", []))
        self.assertFalse(self.db.exists())
        self.assertEqual(requested_tools("放首歌。" + start + "不用设置了。"), ["play_music"])
        for tail in ("我同事说，不用设置了。", "不要取消八点的提醒。", "别提醒我去取件以外的事。"):
            self.assertEqual(requested_tools(start + tail), ["set_reminder"])
        for task in ("取消提醒", "不要取消提醒"):
            self.assertEqual(requested_tools(f"08:00提醒我{task}。"), ["set_reminder"])

    def test_uncertain_withdrawal_or_incomplete_change_never_selects_a_tool(self):
        for i, tail in enumerate(("取消25:00的提醒。", "别在25:00提醒我取件。", "提醒时间改到九点。",
                                  "取消明早的提醒。")):
            with self.subTest(tail=tail):
                self.db = self.db.with_name(f"ambiguous-{i}.db")
                reply, calls = self.run_request("明天08:00提醒我取件。" + tail, "明天08:00", "取件")
                self.assertIn("请确认", reply)
                self.assertEqual(len(calls), 2)
                with closing(sqlite3.connect(self.db)) as db:
                    self.assertEqual(db.execute("SELECT count(*) FROM companion_tools").fetchone(), (0,))

    def test_only_a_copied_request_boundary_can_overlap_the_task(self):
        for i, (text, proposed, expected) in enumerate((
            ("明天10:00提醒我还书。", "我还书", "还书"),
            ("明天10:00提醒我不要开车。", "提醒我不要开车", "不要开车"),
            ("请提醒我明天10:00交表。", "提醒我明天10:00交表", "交表"),
            ("明天10:00提醒我提醒我妈吃饭。", "提醒我妈吃饭", "提醒我妈吃饭"),
            ("明天10:00提醒我我写的卡片要带上。", "我写的卡片要带上", "我写的卡片要带上"),
        )):
            with self.subTest(proposed=proposed):
                self.db = self.db.with_name(f"overlap-{i}.db")
                reply, _ = self.run_request(text, "明天10:00", proposed)
                self.assertEqual(reply, f"已模拟设置提醒：明天10:00，{expected}。")

        for text, task in (
            ("明天10:00提醒我还书。", "别提醒我还书"),
            ("明天10:00提醒我还书。", "她让我提醒我还书"),
            ("明天10:00提醒我不要开车。", "我开车"),
            ("请提醒我明天10:00交表。", "我交表"),
            ("请提醒我明天10:00交表。", "提醒我10:00交表"),
        ):
            state = AgentState(user_id="a", turn_id="bad", user_input=text)
            with self.assertRaises(DataConflict, msg=task):
                execute_mock(self.db, state, "set_reminder", {"time": "明天10:00", "task": task})

    def test_withdrawal_by_clock_retains_only_a_different_full_request(self):
        text = "明天08:00提醒我拿钥匙。明天10:00提醒我还书。请取消 08:00 的提醒。"
        reply, calls = self.run_request(text, "明天10:00", "还书")
        self.assertEqual(reply, "已模拟设置提醒：明天10:00，还书。")
        self.assertNotIn("拿钥匙", str(calls[-1]))
        for when, task in (("明天08:00", "拿钥匙"), ("10:00", "还书")):
            state = AgentState(user_id="a", turn_id="retry", user_input=text)
            with self.assertRaises(DataConflict):
                execute_mock(self.db, state, "set_reminder", {"time": when, "task": task})
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM companion_tools").fetchone(), (1,))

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
