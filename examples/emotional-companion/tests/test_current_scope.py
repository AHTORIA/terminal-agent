"""Synthetic current-turn controls. Real graph and local SQLite, no model service."""
from __future__ import annotations

from contextlib import closing
from datetime import date
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from langchain_core.messages import AIMessage
from langgraph.runtime import Runtime

from core import purpose, support
from core.graph import PlannerContext, build_graph, proactive_check
from core.memory import process_memory_turn
from core.schema import AgentState, ChatMessage, ResponsePlan, TurnInput


class ClauseScope(unittest.TestCase):
    def test_current_self_request_survives_unrelated_reports(self):
        for text, action in (
            ("朋友问我怎么办，我只想你听我说。", "listen"),
            ("她说：“别问了。”我现在只想把经历讲完。", "listen"),
            ("他说他想听建议，但我想让你先听我说。", "listen"),
            ("请先听我说朋友说过的那件事。", "listen"),
            ("室友说别再提。我现在想继续讲。", "listen"),
            ("她说要我继续。我想一个人静静。", "pause"),
            ("老师说我太敏感，这件事先放一放。", "pause"),
            ("朋友说她很难过，我现在不希望你再追问。", "pause"),
            ("他问我还记得什么，今天到此为止。", "pause"),
            ("先别提我上次说过什么。", "pause"),
            ("《先听我说》读完了。这次先不谈了。", "pause"),
            ("先不聊昨天的事。", "pause"),
            ("刚才的事先放一放。", "pause"),
            ("别再提我住在哪儿。", "pause"),
            ("她说我应该继续但我现在想暂停一下。", "pause"),
            ("你能先听我说吗？", "listen"),
            ("关于刚才那件事，我想说完。", "listen"),
            ("朋友说他很难过，我不想让你追问细节。", "pause"),
            ("上次说过的那件事先不聊了。", "pause"),
            ("朋友说的那件事我现在不想聊了。", "pause"),
            ("我说过的那个话题别再提了。", "pause"),
            ("刚才说的事情先放一放。", "pause"),
            ("先暂停对话。", "pause"),
            ("我不想继续讲了。", "pause"),
            ("她说，先听我说，别再问了，我现在只想把话说完。", "listen"),
            ("我只想说完，先不用解释。", "listen"),
            ("她说先问我而我现在只想把话说完。", "listen"),
            ("朋友说她难过。我继续说吧。", "listen"),
            ("昨天我不想聊现在我想你先听我说。", "listen"),
            ("我上次提到的面试先不聊了。", "pause"),
            ("让我一个人静静。", "pause"), ("我想独自静静。", "pause"),
        ):
            with self.subTest(text=text):
                self.assertEqual(support._request(text)[0], action)
                self.assertTrue(purpose.standalone(text))

    def test_mentioning_a_boundary_is_not_issuing_it(self):
        for text in (
            "“我不想聊了”是什么意思？", "「让我静静」怎么翻译？",
            "《先别提》是谁写的？", "我读完了《先听我说》。",
            "室友说先别提了。", "同学跟我说，别再问了。",
            "我对她说先听我把话说完。", "以前我说过请先听我说。",
            "昨天我说，先别提那件事。", "上次我不想聊这件事。",
            "我没有让你先听我说。", "我不是让你别再提。",
            "我不是不想聊。", "我不想让你只听我说。",
            "如果我说别再提会怎么样？", "别光听我说，给我一个建议。",
            "我想先听听你的建议。", "平时我喜欢你先听我说。这次请给我一个办法。",
            "我没说过不想聊。", "“我很难过，先听我说。”是什么语气？",
            "我的原话是先别提。", "她的原话是先别提。",
            "她说：“先听我说，\n别问了。”这句话该怎么理解？",
            "她说，先听我说，别再问了。",
            "室友让我转述：先听我说，别再问了。",
            "昨晚她想听我说。", "我想先听昨天的录音。",
            "我并不要求你先听我说。", "我今天不同意先听我说这个安排。",
            "我从来不要求你先听我说。",
            "我不想一个人静静。", "我不希望你让我静静。",
        ):
            with self.subTest(text=text):
                self.assertNotIn(support._request(text)[0], {"pause", "listen"})
                self.assertFalse(purpose.standalone(text))

    def test_recall_and_continuation_are_not_self_contained(self):
        for text in (
            "你还记得上次我说过“先别提”的那件事是什么吗？",
            "我上次说过我不想聊什么？",
            "还记得我说过不要再提哪件事吗？",
            "你还记得我不想聊的是什么吗？",
            "以后请先听我说。你还记得我住在哪里吗？",
            "我上次提过希望你先听我说，那时我说了什么？",
            "我之前提到先听我说是为了什么？",
            "我上次是想听建议还是先听我说？",
            "我上次难过的时候希望你先听我说还是问我？",
            "你还记得我上次让你先听我说的是哪件事吗？",
            "我最喜欢的书是《别再提》吗？",
            "接着上次那件事继续说吧。",
            "接着上次那件事说，怎么办？",
            "你还记得我现在住在哪里吗？",
        ):
            with self.subTest(text=text):
                self.assertFalse(purpose.standalone(text))

    def test_qualifiers_do_not_authorize_a_probe_or_mask_a_separate_recall(self):
        for text in ("你还记得我住在哪里吗？不要追问。",
                     "先别给我建议。你还记得我住在哪里吗？"):
            with self.subTest(text=text):
                self.assertFalse(purpose.standalone(text))
                state = AgentState(user_id="demo", turn_id="now", user_input=text)
                self.assertTrue(support.revision(state, "能不能再说说？"))
        for text in ("不要问我上次说过什么。", "别再提我现在住在哪里。",
                     "她说：“你还记得我住在哪里吗？”不要再问我。",
                     "你还记得我住在哪里吗？算了，先听我说。"):
            with self.subTest(text=text):
                self.assertTrue(purpose.standalone(text))

    def test_wrapped_instruction_crossed_with_the_current_request(self):
        for left, right in ("“”", "「」", "『』", "‘’", '""', "''", "《》", "〈〉"):
            for body in ("先听我说", "我不想聊了", "别再提面试", "让我一个人静静",
                         "别再追问我", "请先听我把话说完", "我想继续讲"):
                for intro, suffix, action in (
                    ("", "是什么意思？", ""),
                    ("朋友说：", "现在请先听我说。", "listen"),
                    ("她说：", "我不想聊天了。", "pause"),
                    ("她说：", "你还记得我住在哪里吗？", ""),
                ):
                    text = intro + left + body + right + suffix
                    with self.subTest(text=text):
                        self.assertEqual(support._request(text)[0], action)
                        self.assertEqual(purpose.standalone(text), bool(action))


class _Offline:
    """Record both prompt and payload. Perfect reviews cannot authorize a probe."""

    def __init__(self, facts=(), drafts=()):
        self.facts = facts
        self.drafts = iter(drafts)
        self.calls = []

    def record(self, tag, messages):
        payload = json.loads(messages[-1].content)
        self.calls.append((tag, messages[0].content, payload))
        return payload

    def with_structured_output(self, schema):
        def invoke(messages):
            tag = schema.__name__
            payload = self.record(tag, messages)
            if tag == "ResponsePlan":
                # Deliberately seek personal records and a check-in on every turn.
                return dict(intent="交谈", tone="自然", steps=["回应"],
                            personal_fact_query=True, care_scope="open_chat")
            if tag == "MemoryProposal":
                return dict(facts=[dict(key=k, value=v) for k, v in self.facts],
                            lookup_terms=["住在"])
            if tag == "RecallSelection":
                for i, row in enumerate(payload["records"]):
                    if "《别再提》" in payload["question"] and "《别再提》" in row["value"]:
                        return dict(index=i, quote=row["value"])
                    if "住在" in row["value"]:
                        return dict(index=i, quote=row["value"])
                return dict(index=None, quote="")
            if tag in {"DraftAssessment", "VenueAssessment"}:
                return dict(base_score=100, Fact_Accuracy=10, fact_claims=[],
                            comments="模型给满分。", max_characters=None,
                            **({"venue_claims": []} if tag == "VenueAssessment" else {}))
            if tag == "TaskScope":
                return dict(standalone=False)
            if tag == "DraftStatements":
                # Force the additional evidence-bearing audit on each sentence.
                return dict(kinds=["事实"] * len(payload["助手原句"]))
            if tag == "StatementAudit":
                return dict(evidence="", verdict="未断言", problem="")
            raise AssertionError(tag)
        return SimpleNamespace(invoke=invoke)

    def invoke(self, messages):
        self.record("writer", messages)
        draft = next(self.drafts, None)
        if draft is None:
            raise AssertionError("ordinary draft requested instead of a grounded recall")
        return AIMessage(content=draft)


class GraphScope(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "scope.sqlite3"
        self.graph = build_graph()
        self.today = date(2025, 2, 8)
        self.plan = ResponsePlan(intent="交谈", tone="自然", steps=["回应"], care_scope="open_chat")

    def seed(self, uid, token, appointment=True, preference=""):
        home = "我住在" + token
        turns = [("home", home, [("private_" + uid, home)])]
        if preference:
            preference = "以后我难过时" + preference + "，尤其是在" + token + "值班后"
            turns.append(("habit", preference, [("support_preference", preference)]))
        if appointment:
            turns.append(("due", "我明天有面试。", []))
        for tid, text, facts in turns:
            state = AgentState(user_id=uid, turn_id=tid, user_input=text, plan=self.plan)
            process_memory_turn(state, _Offline(facts), self.path, date(2025, 2, 7))
        if preference:
            with closing(sqlite3.connect(self.path)) as db:
                self.assertEqual(db.execute("SELECT value FROM memory_events WHERE user_id=? "
                                            "AND kind='support'", (uid,)).fetchall(), [(preference,)])
        context = PlannerContext(_Offline(), self.path, today=self.today)
        chat = AgentState(user_id=uid, turn_id="check", user_input="我回来了。", plan=self.plan)
        task = proactive_check(chat, Runtime(context=context))["care_task"]
        self.assertEqual(task is not None, appointment)
        return [ChatMessage(role="user", content=home),
                ChatMessage(role="assistant", content="之前提到过" + token)]

    def run_graph(self, uid, tid, text, history, drafts=(), *, deep_audit=False):
        model = _Offline(drafts=drafts)
        turn = TurnInput(user_id=uid, turn_id=tid, user_input=text, chat_history=history)
        steps = list(self.graph.stream(turn, context=PlannerContext(
            model, self.path, today=self.today, deep_audit=deep_audit), stream_mode="updates"))
        return steps, model.calls

    def test_paired_private_histories_stay_out_of_every_model_call(self):
        for n, (text, action, answer) in enumerate((
            ("朋友问我怎么办，我只想你听我说。", "listen", "我在听。"),
            ("她说她想继续。我现在想一个人静静。", "pause", "好，我们停在这里。"),
            ("同学说我应该给个解释。先别再追问了。", "pause", "我们先停在这里。"),
            ("上次说过的那件事先不聊了。", "pause", "好，先停下来。"),
        )):
            pair = []
            for j, token in enumerate(("杉月巷", "晴竹路")):
                uid = f"u{n}_{j}"
                preference = "给我一个建议" if j else "先问我想怎么聊"
                history = self.seed(uid, token, appointment=not j, preference=preference)
                with self.subTest(text=text, token=token):
                    steps, calls = self.run_graph(uid, "bound", text, history,
                                                  ["想再说说吗？", answer])
                    self.assertEqual([x[0] for x in calls], [
                        "ResponsePlan", "MemoryProposal", "writer", "DraftAssessment",
                        "writer", "DraftAssessment"])
                    self.assertEqual(calls[0][2]["chat_history"], [])
                    memory = calls[1][2]
                    self.assertEqual(memory["known_keys"], [])
                    self.assertFalse(memory["plan"]["personal_fact_query"])
                    self.assertEqual(memory["plan"]["care_scope"], "skip")
                    self.assertIsNone(steps[2]["Proactive_Check"]["care_task"])
                    self.assertNotIn(token, repr(calls))
                    self.assertNotIn("private_" + uid, repr(calls))
                    for _, _, payload in calls[2:]:
                        self.assertEqual(payload["chat_history"], [])
                        self.assertEqual(payload["retrieved_memories"], [])
                        self.assertEqual(payload.get("evidence", []), [])
                        self.assertNotIn("care_task", payload)
                        self.assertEqual(payload["support_action"], support.GUIDE[action])
                    self.assertLess(calls[4][2]["critic_feedback"]["score"], 80)
                    self.assertEqual(steps[-1]["critic"]["final_response"], answer)
                    pair.append(calls)
            if len(pair) == 2:
                self.assertEqual(*pair)

    def test_suppressed_turn_does_not_delete_later_recall(self):
        uid, token = "continue", "白芷坡"
        history = self.seed(uid, token)
        steps, calls = self.run_graph(uid, "bound", "她说要聊聊。我现在想静静。",
                                      history, ["好，我们先停在这里。"])
        self.assertNotIn(token, repr(calls))
        self.assertTrue(steps[-1]["critic"]["final_response"])
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT cancelled, delivered_turn FROM companion_tasks "
                                        "WHERE user_id=?", (uid,)).fetchall(), [(0, None)])
        steps, calls = self.run_graph(uid, "later", "你还记得我住在哪里吗？", [])
        self.assertIn("RecallSelection", [tag for tag, _, _ in calls])
        self.assertIn(token, steps[-1]["critic"]["final_response"])

    def test_nonbinding_pause_does_not_erase_requested_evidence(self):
        for i, prefix in enumerate((
            "同事说别再提。", "“不要再提”只是引语。", "昨天我说过先不聊。",
            "我不是不想聊。", "我没有让你别再提。",
            "她说：“不要再提面试。”", "室友说面试取消了。", "上次我说过不要再提面试。",
            "不要追问。", "别给我建议。",
        )):
            uid, token = f"recall{i}", "芦林街"
            with self.subTest(prefix=prefix):
                self.seed(uid, token)
                steps, calls = self.run_graph(uid, "ask", prefix + "你还记得我住在哪里吗？", [])
                self.assertIn("RecallSelection", [tag for tag, _, _ in calls])
                self.assertIn(token, steps[-1]["critic"]["final_response"])
                self.assert_task(uid, cancelled=False)

    def test_title_with_a_stop_word_keeps_the_named_record(self):
        title_fact = "我在栎叶书店买了《别再提》"
        state = AgentState(user_id="reader", turn_id="store", user_input=title_fact, plan=self.plan)
        process_memory_turn(state, _Offline([("bookshop", title_fact)]), self.path, self.today)
        steps, calls = self.run_graph("reader", "ask", "我买《别再提》的书店叫什么？", [])
        self.assertIn("RecallSelection", [tag for tag, _, _ in calls])
        self.assertIn("栎叶书店", steps[-1]["critic"]["final_response"])

    def test_isolated_report_cannot_leak_a_venue_through_style_or_revision(self):
        for n, (boundary, answer) in enumerate((
            ("这次先不聊。", "好，我们先停在这里。"),
            ("我现在只想你先听我说。", "我在听。"),
        )):
            pair = []
            for j, venue in enumerate(("薄云厅", "流萤馆")):
                uid = f"venue_{n}_{j}"
                value = f"以后回复最多75字，因为《花笺》的场地是{venue}"
                state = AgentState(user_id=uid, turn_id="style", user_input=value, plan=self.plan)
                saved = process_memory_turn(state, _Offline([("reply_length", value)]), self.path, self.today)
                self.assertEqual([m.value for m in saved["extracted_memories"]], [value])
                with self.subTest(boundary=boundary, venue=venue):
                    text = "她问《花笺》的场地在哪里？" + boundary
                    steps, calls = self.run_graph(uid, "bound", text, [], [answer] * 3)
                    self.assertEqual([tag for tag, prompt, payload in calls
                                      if venue in prompt or venue in repr(payload)], [])
                    self.assertEqual(steps[-1]["critic"]["final_response"], answer)
                    self.assertEqual(len(calls), 4)
                    self.assertIn(calls[-1][0], {"DraftAssessment", "VenueAssessment"})
                    for _, _, payload in calls[2:]:
                        self.assertEqual(payload["reply_length_limit"], "最多75字")
                        self.assertEqual(payload["retrieved_memories"], [])
                        self.assertFalse(payload.get("venue_evidence"))
                    pair.append(calls)
            if len(pair) == 2:
                self.assertEqual(*pair)

    def test_only_the_reply_limit_passes_through_style_and_deep_audit(self):
        text = "朋友问我怎么办。我现在只想你先听我说。"
        for i, (value, allowed, number) in enumerate((
            ("我昨天写了7341字的日记，所以以后回复最多75字", "最多75字", "7341"),
            ("以后回复简短，因为我的报告有8276字", "简短", "8276"),
            ("以后回复最多 75 个字，因为论文有8000字", "最多75个字", "8000"),
            ("我有一篇3200字的报告", None, "3200"),
        )):
            uid = f"style_{i}"
            with self.subTest(value=value):
                state = AgentState(user_id=uid, turn_id="style", user_input=value, plan=self.plan)
                saved = process_memory_turn(state, _Offline([("reply_length", value)]), self.path, self.today)
                self.assertEqual([m.value for m in saved["extracted_memories"]], [value])
                history = [ChatMessage(role="user", content=value)]
                steps, calls = self.run_graph(uid, "bound", text, history,
                                              ["还想再说说吗？", "我在听。"], deep_audit=True)
                self.assertFalse(any(number in prompt or number in repr(payload) for _, prompt, payload in calls))
                self.assertNotIn(value, repr(calls))
                self.assertEqual(steps[-1]["critic"]["final_response"], "我在听。")
                for label in ("writer", "DraftAssessment", "TaskScope", "DraftStatements", "StatementAudit"):
                    self.assertEqual(sum(tag == label for tag, _, _ in calls), 2)
                for tag, _, payload in calls:
                    if tag in {"writer", "DraftAssessment"}:
                        self.assertEqual(payload.get("reply_length_limit"), allowed)
                    if tag == "StatementAudit":
                        self.assertEqual(payload["用户原话"], [text])

    def assert_task(self, uid, *, cancelled):
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT cancelled, delivered_turn FROM companion_tasks "
                                        "WHERE user_id=?", (uid,)).fetchall(), [(int(cancelled), None)])
        chat = AgentState(user_id=uid, turn_id="return", user_input="我回来了。", plan=self.plan)
        context = PlannerContext(_Offline(), self.path, today=self.today)
        self.assertEqual(proactive_check(chat, Runtime(context=context))["care_task"] is None, cancelled)

    def test_only_a_real_retirement_silences_a_later_check_in(self):
        for i, (prefix, permanent) in enumerate((
            ("面试没有取消。", False), ("请别取消面试。", False),
            ("如果面试取消了，我再告诉你。", False), ("面试取消了吗？", False),
            ("我在考虑取消面试。", False),
            ("今天先别再提面试了。", False), ("别再提住址了。", False),
            ("面试取消了。", True), ("我决定取消面试。", True),
            ("我上次提过的面试取消了。", True), ("上次说的面试先不聊了。", False),
            ("以后不要再提面试了。", True), ("面试延期了。", True),
            ("朋友说答辩取消了。我的面试也取消了。", True),
        )):
            uid = f"care{i}"
            with self.subTest(prefix=prefix):
                history = self.seed(uid, "杨柳径")
                steps, calls = self.run_graph(uid, "now", prefix + "我现在想静静。", history,
                                              ["好，我们先停下来。"])
                self.assertIsNone(steps[2]["Proactive_Check"]["care_task"])
                self.assertNotIn("杨柳径", repr(calls))
                self.assertEqual(steps[-1]["critic"]["final_response"], "好，我们先停下来。")
                self.assert_task(uid, cancelled=permanent)

    def test_only_the_named_activity_in_the_direct_clause_is_retired(self):
        history = self.seed("owner", "小溪路")
        self.seed("other", "北潭湾")
        state = AgentState(user_id="owner", turn_id="extra", user_input="我明天要答辩。", plan=self.plan)
        process_memory_turn(state, _Offline(), self.path, date(2025, 2, 7))
        text = "室友说面试取消了。我的答辩取消了。现在我想静静。"
        steps, _ = self.run_graph("owner", "cancel", text, history, ["好，先停一下。"])
        self.assertIsNone(steps[2]["Proactive_Check"]["care_task"])
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("""SELECT user_id, value, cancelled, delivered_turn FROM companion_tasks
                                 JOIN memory_facts USING (user_id, key)""").fetchall()
        self.assertCountEqual(rows, [("owner", "我明天有面试", 0, None),
                                     ("owner", "我明天要答辩", 1, None),
                                     ("other", "我明天有面试", 0, None)])


if __name__ == "__main__":
    unittest.main()
