"""A relative's plans can be conversation facts without being the user's own agenda."""
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import date
from pathlib import Path

from langgraph.runtime import Runtime

from core.care import pending_care, upcoming_tasks
from core.graph import PlannerContext, memory_node
from core.schema import AgentState, ResponsePlan
from test_critic_routes import ScriptedModel, structured


class TaskOwnershipTests(unittest.TestCase):
    today = date(2026, 12, 8)

    def test_a_proposal_does_not_authorize_someone_elses_task(self):
        for text in ("我妹妹明天面试", "我的同事明天要答辩", "明天我朋友考英语", "明天妈妈开会",
                     "我同学说：“我明天面试。”", "我收到消息「别担心，我明天有比赛。」",
                     '朋友说 "不用来，我明天演出，后天比赛。"', "我室友明天去复诊",
                     "如果拿到邀请，我明天面试。", "要是下雨，明天比赛"):
            with self.subTest(text=text):
                self.assertEqual(upcoming_tasks(text, "turn", self.today, [text, "面试", "复诊"]), [])

    def test_a_date_or_a_first_character_is_not_evidence_of_participation(self):
        for text in ("我导师明天面试", "我的邻居明天要开会", "我家小猫明天复诊", "明天小周比赛",
                     "明天上午张老师开会", "明天我表姐面试", "我担心小林明天的面试", "我祝你明天答辩顺利",
                     "我同桌刚才说过，明天开会", "朋友说，明天我有比赛", "我今天没有考试", "我明天不参加面试", "我明天也许去演出",
                     "明天八点提醒我去面试", "我刚收到消息 '好消息，明天我面试。'"):
            with self.subTest(text=text):
                self.assertEqual(upcoming_tasks(text, "turn", self.today, [text, "面试", "比赛"]), [])

    def test_no_exam_is_inferred_from_an_unrelated_word(self):
        for text in ("我明天考虑一下", "我今天思考了很多", "明天参考这个方案", "我明天查一下考试成绩"):
            with self.subTest(text=text):
                self.assertEqual(upcoming_tasks(text, "turn", self.today, []), [])

    def test_keep_qualified_first_person_events_without_a_model_proposal(self):
        for text in ("我明天英语考试", "我后天要毕业答辩", "我明天上午十点技术面试",
                     "我明天去学校交作业", "我和朋友明天去乐队演出"):
            with self.subTest(text=text):
                rows = upcoming_tasks(text, "turn", self.today, [])
                self.assertEqual([t.quote for t in rows], [text])
        for text in ("我今天在看面试的帖子", "我今天还在看她的比赛", "我明天要准备面试材料",
                     "我今天在讨论明天的考试", "我今天参加了比赛", "我今天刚结束答辩", "明天小林面试"):
            with self.subTest(text=text):
                self.assertEqual(upcoming_tasks(text, "turn", self.today, []), [])

    def test_keep_personal_participation_and_independent_statements(self):
        for text, expected in (
            ("我明天面试。", "我明天面试"),
            ("明天考英语。", "明天考英语"),
            ("我的面试是明天。", "我的面试是明天"),
            ("我明天陪妹妹去面试。", "我明天陪妹妹去面试"),
            ("我和同学明天要比赛。", "我和同学明天要比赛"),
            ("我明天参加“星桥杯”比赛。", "我明天参加“星桥杯”比赛"),
            ("我朋友说「明天开会」，我后天答辩。", "我后天答辩"),
            ("如果明天考英语，我会紧张。我后天有演出。", "我后天有演出"),
            ("我明天去复诊。", "我明天去复诊"),
            ("明天我陪她去面试。", "明天我陪她去面试"),
            ("我和他明天要比赛。", "我和他明天要比赛"),
            ("我明天考吉他。", "我明天考吉他"),
            ("我明天有一场英语考试。", "我明天有一场英语考试"),
            ("我的毕业答辩在后天。", "我的毕业答辩在后天"),
            ("明天上午九点开会。", "明天上午九点开会"),
            ("我表姐明天面试，我后天开会。", "我后天开会"),
            ("我外婆明天上午比赛，我后天参加朗读比赛。", "我后天参加朗读比赛"),
            ("我明天要去参加市级羽毛球比赛。", "我明天要去参加市级羽毛球比赛"),
            ("明天早上参加研究生答辩。", "明天早上参加研究生答辩"),
        ):
            with self.subTest(text=text):
                rows = upcoming_tasks(text, "turn", self.today, ["去复诊"])
                self.assertEqual([t.quote for t in rows], [expected])
                self.assertIn(rows[0].quote, text)

    def test_relative_fact_does_not_displace_my_check_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.db"
            family = "我妹妹明天面试"
            mine = "我后天答辩"
            proposal = structured("MemoryProposal", {
                "facts": [{"key": "sister_interview", "value": family}],
                "lookup_terms": [], "important_tasks": [family, mine],
            })
            model = ScriptedModel(messages=iter([proposal]))
            runtime = Runtime(context=PlannerContext(model, path, today=self.today))
            state = AgentState(user_id="a", turn_id="seed", user_input=f"{family}，{mine}。",
                               plan=ResponsePlan(intent="回应", tone="自然", steps=["确认"]))
            update = memory_node(state, runtime)
            self.assertEqual(memory_node(state, runtime), update)
            self.assertEqual(len(model.requests), 1)
            after = AgentState(user_id="a", turn_id="next", user_input="我回来了")
            selected = pending_care(path, after, date(2026, 12, 9))
            self.assertIsNotNone(selected)
            self.assertEqual((selected.quote, selected.due_on), (mine, "2026-12-10"))
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM companion_tasks").fetchone(), (1,))
                self.assertEqual(db.execute("SELECT value FROM memory_facts WHERE key='sister_interview'").fetchone(),
                                 (family,))
