import json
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
                model = self.model(cites, passed)
                # A compound request still goes through generation and citation checks.
                result = answer_with_transcript(model, lines, "谁要面试？是哪一天？", [])
                self.assertGreaterEqual(model.with_structured_output.call_count, 1)
                self.assertIn("〔1〕小林：「我周五面试。」", result)
                self.assertNotIn("小林周五面试。", result)  # unverified generated prose is discarded

    def test_source_fallback_preserves_negation_and_all_matching_speakers(self):
        lines = parse_transcript("阿兰：我不去面试。\n小雨：是我去面试。")
        result = source_lookup(lines, "记录里谁要面试？是哪一天？")
        self.assertIn("〔1〕阿兰：「我不去面试。」", result)
        self.assertIn("〔2〕小雨：「是我去面试。」", result)
        self.assertEqual(source_lookup(lines, "谁要旅行？"), NO_EVIDENCE)
        self.assertEqual(source_lookup(lines, "面试在几号楼？"), NO_EVIDENCE)

    def test_direct_lookup_cannot_invent_another_participant_from_an_ambiguous_reply(self):
        lines = parse_transcript("小林：我周三参加木工课。\n小雨：我晚一点来。")
        model = Mock()
        model.with_structured_output.side_effect = [
            Mock(invoke=Mock(return_value={
                "answer": "小林和小雨要参加木工课。",
                "citations": [{"line": 1, "quote": lines[0].text}, {"line": 2, "quote": lines[1].text}],
            })),
            Mock(invoke=Mock(return_value={"supported": True})),
        ]
        reply = answer_with_transcript(model, lines, "谁要参加木工课？", [])
        self.assertIn("〔1〕小林：「我周三参加木工课。」", reply)
        self.assertNotIn("小雨", reply)
        model.with_structured_output.assert_not_called()

    def test_direct_lookup_preserves_denials_and_mentions_of_other_people(self):
        lines = parse_transcript("青禾：我没报名读书会。\n穆阳：小宁报名读书会了。")
        model = Mock()
        model.with_structured_output.side_effect = AssertionError("literal lookup should not call the model")
        for question in ("谁提到了读书会？", "记录里谁说过「读书会」？"):
            reply = answer_with_transcript(model, lines, question, [])
            self.assertIn("仅标明发言人", reply)
            self.assertIn("〔1〕青禾：「我没报名读书会。」", reply)
            self.assertIn("〔2〕穆阳：「小宁报名读书会了。」", reply)
        model.with_structured_output.assert_not_called()

    def test_quoted_topics_preserve_punctuation_and_question_particles(self):
        lines = parse_transcript("甲：你好吗？\n乙：你好，今晚见。\n丙：我只记得山里的事。\n丁：山里有雾。")
        model = Mock()
        for question, i in (("谁说过“你好吗”？", 1), ("谁说过「你好，今晚见。」？", 2),
                            ("哪位提到《山里的事》？", 3), ("谁提到‘山里的事’？", 3)):
            with self.subTest(question=question):
                for reply in (answer_with_transcript(model, lines, question, []),
                              source_lookup(lines, question + "请补充日期。")):
                    self.assertIn(f"〔{i}〕", reply)
                    self.assertEqual(reply.count("〔"), 1)
        model.with_structured_output.assert_not_called()

    def test_invalid_or_partial_quoted_topic_cannot_authorize_a_literal_answer(self):
        lines = parse_transcript("甲：你好。")
        for question in ("谁说过「你好”？", "谁说过“你好，明天走”？", "谁说过“你好？"):
            with self.subTest(question=question):
                model = self.model([])
                self.assertEqual(answer_with_transcript(model, lines, question, []), NO_EVIDENCE)
                model.with_structured_output.assert_called_once()

    def test_direct_lookup_does_not_silently_select_a_subset_of_long_or_many_matches(self):
        for raw in ("小林：面试" + "呀" * 239, "小林：面试。\n" * 4):
            model = self.model([])
            result = answer_with_transcript(model, parse_transcript(raw), "谁要面试？", [])
            self.assertEqual(result, NO_EVIDENCE)
            model.with_structured_output.assert_called_once()

    def test_nonliteral_and_multipart_requests_keep_the_reviewed_route(self):
        lines = parse_transcript("小林：我周五面试。")
        for question in ("谁要去应聘？", "谁要面试？请替我写句祝福。", "请帮我概括这段对话。"):
            with self.subTest(question=question):
                model = self.model([{"line": 1, "quote": "我周五面试。"}])
                reply = answer_with_transcript(model, lines, question, [])
                self.assertTrue(reply.startswith("小林周五面试。"))
                self.assertEqual(model.with_structured_output.call_count, 2)

    def test_web_reference_session_and_personal_memory_isolation(self):
        model = self.model([{"line":1,"quote":"我周五面试。"}])
        with patch.object(app.model_api, "configured_model", return_value=model):
            view = AppTest.from_file(str(Path(app.__file__)), default_timeout=20).run()
            self.assertFalse(view.exception)
            db_file = Path(view.session_state["storage"].name) / "memory.sqlite3"
            with closing(sqlite3.connect(db_file)) as db:
                db.execute("CREATE TABLE memory_facts (value TEXT)")
            view.text_area[0].input("小林：我周五面试。\n小雨：加油。")
            next(b for b in view.button if b.label=="导入到当前对话").click().run()
            view.chat_input[0].set_value("谁要面试？").run()
            self.assertFalse(view.exception)
            self.assertIn("〔1〕小林：「我周五面试。」", view.session_state["history"][-1].content)
            model.with_structured_output.assert_not_called()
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
