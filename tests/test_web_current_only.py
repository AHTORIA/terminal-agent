import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

import app


class CurrentOnlyPageTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.should_fail = False
        model = Mock()
        model.with_structured_output.side_effect = lambda schema: Mock(
            invoke=lambda messages: self.answer(schema.__name__, messages)
        )
        model.invoke.side_effect = lambda messages: self.answer("draft", messages)
        app.st.cache_resource.clear()
        self.addCleanup(app.st.cache_resource.clear)
        change = patch.object(app.model_api, "configured_model", return_value=model)
        change.start()
        self.addCleanup(change.stop)
        self.page = AppTest.from_file(str(Path(app.__file__)), default_timeout=20).run()
        self.assertFalse(self.page.exception)
        self.addCleanup(self.page.session_state["storage"].cleanup)

    def answer(self, name, messages):
        data = json.loads(messages[-1].content)
        self.calls.append((name, data))
        if self.should_fail:
            raise TimeoutError
        seed = data.get("user_input") == "我喜欢拼图，只回收到"
        return {
            "ResponsePlan": dict(intent="回应", tone="自然", steps=["确认"]),
            "MemoryProposal": dict(facts=[dict(key="hobby", value="拼图")] if seed else [], lookup_terms=["hobby"]),
            "draft": AIMessage(content="收到"),
            "DraftAssessment": dict(base_score=90, comments="通过", Fact_Accuracy=10,
                                    max_characters=None, fact_claims=[]),
        }[name]

    def send(self, text):
        self.calls.clear()
        self.page.chat_input[0].set_value(text).run()
        self.assertFalse(self.page.exception)
        self.assertEqual(bool(self.page.session_state["failure"]), self.should_fail)

    def test_only_personal_chat_offers_the_database_backed_shortcut(self):
        page = self.page
        self.assertEqual(page.button(key="topic_2").label, "记个提醒")
        page.text_area[0].input("合成：周五。")
        next(b for b in page.button if b.label == "导入到当前对话").click().run()
        self.assertNotIn("topic_2", [b.key for b in page.button])
        self.assertIn("topic_1", [b.key for b in page.button])
        page.toggle[0].set_value(False).run()
        self.assertIn("topic_2", [b.key for b in page.button])
        page.checkbox(key="current_only").check().run()
        self.assertNotIn("topic_2", [b.key for b in page.button])
        self.assertIn("topic_1", [b.key for b in page.button])
        self.assertEqual(self.calls, [])

    def test_no_attachment_or_personal_database_in_either_direction(self):
        page = self.page
        self.send("我喜欢拼图，只回收到")
        page.text_area[0].input("小林：周五。")
        next(b for b in page.button if b.label == "导入到当前对话").click().run()
        page.checkbox(key="current_only").check().run()
        self.assertFalse(page.session_state["reference_lines"])
        self.assertFalse(page.text_area)
        with patch("sqlite3.connect", side_effect=AssertionError("unexpected database access")):
            self.send("代号蓝风铃，只回收到")
            self.assertNotIn("拼图", str(self.calls))
            self.assertNotIn("周五", str(self.calls))
            self.assertEqual([n for n, p in self.calls], ["ResponsePlan", "draft", "DraftAssessment"])
            self.send("今天有点累，只回收到")
            self.assertNotIn("蓝风铃", str(self.calls))
            page.button(key="new_chat").click().run()
            self.assertTrue(page.checkbox(key="current_only").value)
            self.send("独立消息，只回收到")
        page.checkbox(key="current_only").uncheck().run()
        self.send("普通聊天，只回收到")
        self.assertIn("拼图", str(self.calls))
        self.assertNotIn("独立消息", str(self.calls))

    def test_one_turn_no_save_omits_both_message_and_reply_without_resetting_chat(self):
        self.send("我喜欢拼图，只回收到")
        before = list(self.page.session_state["history"])

        def acknowledgements():
            return sum('class="row assistant"' in item.value and "收到" in item.value for item in self.page.markdown)

        visible = acknowledgements()
        with patch("sqlite3.connect", side_effect=AssertionError("storage accessed")):
            self.send("这条不要保存。我给松鼠取名蓝风铃，只回收到")
        self.assertEqual([name for name, _ in self.calls], ["ResponsePlan", "draft", "DraftAssessment"])
        self.assertIn("蓝风铃", str(self.calls))
        self.assertNotIn("拼图", str(self.calls))
        self.assertEqual(self.page.session_state["history"], before)
        self.assertIsNone(self.page.session_state["pending"])
        self.assertTrue(any("本条" in w.value for w in self.page.info))
        self.assertEqual(acknowledgements(), visible + 1)
        self.page.run()
        self.assertEqual(acknowledgements(), visible)
        self.send("继续刚才的话，只回收到")
        self.assertNotIn("蓝风铃", str(self.calls))
        self.assertIn("拼图", str(self.calls))

    def test_explicit_memory_destination_does_not_replay_or_read_an_attachment(self):
        self.send("我喜欢拼图，只回收到")
        page = self.page
        page.text_area[0].input("合成标签：周五。")
        next(b for b in page.button if b.label == "导入到当前对话").click().run()
        before = list(page.session_state["history"])
        for prompt in ("请不要把这条消息存进长期记忆。", "这条不要记下来。"):
            with self.subTest(prompt=prompt):
                self.send(prompt + "新代号风铃，只回收到")
                self.assertEqual([name for name, _ in self.calls], ["ResponsePlan", "draft", "DraftAssessment"])
                self.assertNotIn("拼图", str(self.calls))
                self.assertNotIn("合成标签", str(self.calls))
                self.assertEqual(page.session_state["history"], before)
                self.assertIsNone(page.session_state["pending"])
        page.toggle[0].set_value(False).run()
        self.send("继续聊天，只回收到")
        self.assertIn("拼图", str(self.calls))
        self.assertNotIn("风铃", str(self.calls))

    def test_temporary_turn_with_attachment_or_failure_leaves_no_retry(self):
        page = self.page
        page.text_area[0].input("小林：周五。")
        next(b for b in page.button if b.label == "导入到当前对话").click().run()
        self.send("请不要保存这条消息，代号蓝风铃，只回收到")
        self.assertNotIn("周五", str(self.calls))
        self.assertTrue(page.session_state["reference_lines"])
        self.should_fail = True
        page.chat_input[0].set_value("这条别记，代号松塔").run()
        self.assertFalse(page.exception)
        self.assertTrue(page.warning)
        self.assertIsNone(page.session_state["pending"])
        self.assertFalse(page.session_state["failure"])
        page.run()
        self.assertFalse(page.session_state["history"])
        self.assertFalse(any(b.key == "retry" for b in page.button))
        self.assertNotIn("松塔", str([w.value for w in page.markdown]))

    def test_failed_turn_cannot_be_retried_in_ordinary_chat(self):
        page = self.page
        page.checkbox(key="current_only").check().run()
        self.should_fail = True
        self.send("这一条应当隔离")
        self.assertIsNotNone(page.session_state["pending"])
        page.checkbox(key="current_only").uncheck().run()
        self.assertFalse(page.exception)
        self.assertIsNone(page.session_state["pending"])
        self.assertFalse(any(b.key == "retry" for b in page.button))
        self.assertEqual(len(self.calls), 1)
