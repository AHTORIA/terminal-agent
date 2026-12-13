import json
import os
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest
import app
from web_transcript import NO_EVIDENCE, answer_with_transcript, parse_transcript, source_lookup


class TranscriptTests(unittest.TestCase):
    def test_formats_and_limits(self):
        data = parse_transcript("[10:00] 小林：我周五面试。\n还在准备。\n小雨：加油！")
        self.assertEqual([(x.speaker, x.text) for x in data], [("小林", "我周五面试。\n还在准备。"), ("小雨", "加油！")])
        self.assertEqual(parse_transcript("一段没有署名的文字")[0].speaker, "未注明说话人")
        for rows in ([{"role":"assistant","content":"收到"}], {"messages":[{"speaker":"小雨","text":"收到"}]}):
            self.assertEqual(parse_transcript(json.dumps(rows).encode(), json_file=True)[0].text, "收到")
        for bad in (b"\xff", "[]", "{}", "小林：" + "x"*12000, "张：a\n"*301, '[{"role":"user"}]'):
            with self.subTest(bad=str(bad)[:30]), self.assertRaises(ValueError):
                parse_transcript(bad)

    @staticmethod
    def model(citations, approved=True):
        model = Mock()
        model.with_structured_output.side_effect = [
            Mock(invoke=Mock(return_value={"answer":"小林周五面试。","citations":citations})),
            Mock(invoke=Mock(return_value={"supported":approved})),
        ]
        return model

    def test_invalid_quotes_and_failed_attribution_review(self):
        lines = parse_transcript("小林：我周五面试。\n小雨：加油。")
        for cites, passed in (([],True), ([{"line":3,"quote":"面试"}],True), ([{"line":2,"quote":"面试"}],True),
                              ([{"line":1,"quote":"面试"}],False)):
            with self.subTest(cites=cites):
                result = answer_with_transcript(self.model(cites,passed),lines,"谁要面试？",[])
                self.assertIn("〔1〕小林：「我周五面试。」", result)
                self.assertNotIn("小林周五面试。", result)  # unverified generated prose is discarded

    def test_source_fallback_preserves_negation_and_all_matching_speakers(self):
        lines = parse_transcript("阿兰：我不去面试。\n小雨：是我去面试。")
        result = source_lookup(lines, "记录里谁要面试？是哪一天？")
        self.assertIn("〔1〕阿兰：「我不去面试。」", result)
        self.assertIn("〔2〕小雨：「是我去面试。」", result)
        self.assertEqual(source_lookup(lines, "谁要旅行？"), NO_EVIDENCE)
        self.assertEqual(source_lookup(lines, "面试在几号楼？"), NO_EVIDENCE)

    def test_reference_retains_only_own_nonprivate_questions(self):
        messages = [app.schema.ChatMessage(role="user" if i%2==0 else "assistant",content=x)
                    for i,x in enumerate(["以前的问题","旧资料","普通聊天","你好",
                                          "这次叫我青石","青石你好","问题一","答复一",
                                          "不记录这句","私下的答复","我想念家里","陪你聊聊"])]
        state = Mock(history=messages, private_messages={8,9}, reference_start=4,
                     reference_messages={0,1,4,5,6,7,8,9})
        reference = app.channel_history(state,reference=True)
        ordinary = app.channel_history(state,reference=False)
        self.assertEqual([m.content for m in reference], ["问题一","答复一"])
        self.assertEqual([m.content for m in ordinary], ["普通聊天","你好","我想念家里","陪你聊聊"])
        self.assertEqual(len(state.history),12)

    def test_web_reference_isolates_both_model_calls(self):
        answer = Mock(invoke=Mock(return_value={"answer":"小林周五面试。",
                                                "citations":[{"line":1,"quote":"我周五面试。"}]}))
        review = Mock(invoke=Mock(return_value={"supported":True}))
        model = Mock()
        model.with_structured_output.side_effect = [answer,review,answer,review]
        app.web_model.clear()
        self.addCleanup(app.web_model.clear)
        with (patch.dict(os.environ, OPENAI_MODEL="isolation-only", OPENAI_API_KEY="",
                         OPENAI_BASE_URL="http://127.0.0.1:1/v1"),
              patch.object(app.st, "secrets", {}),
              patch.object(app.model_api,"configured_model", return_value=model)):
            view = AppTest.from_file(str(Path(app.__file__)), default_timeout=20).run()
            view.session_state["history"] = [
                app.schema.ChatMessage(role="user",content="今天叫我紫笺。"),
                app.schema.ChatMessage(role="assistant",content="好，紫笺。")]
            view.text_area[0].input("小林：我周五面试。")
            next(b for b in view.button if b.label=="导入到当前对话").click().run()
            for question in ("谁要面试？","那是在周几？"):
                view.chat_input[0].set_value(question).run()
                self.assertFalse(view.exception)
            for arm in (answer,review):
                self.assertEqual(arm.invoke.call_count,2)
                packets = [json.loads(c.args[0][-1].content) for c in arm.invoke.call_args_list]
                self.assertEqual(packets[0]["recent_chat"],[])
                self.assertIn("谁要面试",repr(packets[1]["recent_chat"]))
                self.assertNotIn("紫笺",repr(arm.invoke.call_args_list))

    def test_web_reference_session_and_personal_memory_isolation(self):
        model = self.model([{"line":1,"quote":"我周五面试。"}])
        # Explicit fictitious local endpoint. The actual client factory is replaced.
        app.web_model.clear()
        self.addCleanup(app.web_model.clear)
        with (patch.dict(os.environ, OPENAI_MODEL="offline-reference-test", OPENAI_API_KEY="",
                         OPENAI_BASE_URL="http://127.0.0.1:1/v1"),
              patch.object(app.st, "secrets", {}),
              patch.object(app.model_api, "configured_model", return_value=model) as factory):
            view = AppTest.from_file(str(Path(app.__file__)), default_timeout=20).run()
            factory.assert_not_called()
            self.assertFalse(view.exception)
            db_file = Path(view.session_state["storage"].name) / "memory.sqlite3"
            with closing(sqlite3.connect(db_file)) as db:
                db.execute("CREATE TABLE memory_facts (value TEXT)")
            view.text_area[0].input("小林：我周五面试。\n小雨：加油。")
            next(b for b in view.button if b.label=="导入到当前对话").click().run()
            view.chat_input[0].set_value("谁要面试？").run()
            self.assertFalse(view.exception)
            factory.assert_called_once()
            self.assertIn("〔1〕小林：「我周五面试。」", view.session_state["history"][-1].content)
            with closing(sqlite3.connect(db_file)) as db:
                self.assertEqual(db.execute("SELECT * FROM memory_facts").fetchall(), [])
                self.assertEqual(db.execute("SELECT name FROM sqlite_master").fetchall(), [("memory_facts",)])
            next(b for b in view.button if b.label=="移除记录").click().run()
            self.assertEqual(view.session_state["reference_lines"], ())
            self.assertEqual(view.session_state["reference_messages"], {0,1})
            graph = Mock()
            graph.stream.return_value = [
                {"executor":{"draft_response":"你好","draft_count":1}},
                {"critic":{"critic_feedback":app.schema.CriticFeedback(score=90,comments="通过"),
                          "final_response":"你好"}},
            ]
            with patch.object(app.graph_api, "build_graph", return_value=graph):
                app.graph.clear()
                view.chat_input[0].set_value("你好").run()
                self.assertFalse(view.exception)
                self.assertEqual(graph.stream.call_args.args[0].chat_history, [])
                app.graph.clear()
            next(b for b in view.button if b.label=="新对话").click().run()
            self.assertFalse(view.session_state["reference_messages"])
