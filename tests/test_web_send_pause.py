"""Local controls must win over both model routes, including retries."""
import os
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

import app


class ClientStartupTests(unittest.TestCase):
    def setUp(self):
        app.st.cache_resource.clear()
        self.addCleanup(app.st.cache_resource.clear)

    def page(self):
        page = AppTest.from_file(str(Path(app.__file__)), default_timeout=20).run()
        self.assertFalse(page.exception)
        self.addCleanup(page.session_state["storage"].cleanup)
        return page

    def test_initialize_only_on_first_model_turn_and_reuse_on_retry(self):
        model = Mock()
        model.with_structured_output.side_effect = TimeoutError
        with patch.dict(os.environ, OPENAI_MODEL="offline", OPENAI_BASE_URL="http://127.0.0.1:1/v1"), \
                patch.object(app.model_api, "ChatOpenAI", return_value=model) as build:
            page = self.page()
            self.assertFalse(page.chat_input[0].disabled)
            page.button(key="topic_1").click().run()
            page.chat_input[0].set_value("这条别发给模型。").run()
            page.button(key="pause_sending").click().run()
            self.assertTrue(page.chat_input[0].disabled)
            page.button(key="resume_sending").click().run()
            build.assert_not_called()
            page.chat_input[0].set_value("想聊聊今天的事。").run()
            self.assertFalse(page.exception)
            self.assertTrue(page.session_state["failure"])
            page.button(key="retry").click().run()
            self.assertFalse(page.exception)
            build.assert_called_once()
            self.assertEqual(model.with_structured_output.call_count, 2)

    def test_missing_configuration_is_still_visible_on_first_render(self):
        with patch.dict(os.environ, OPENAI_MODEL="", OPENAI_API_KEY=""), \
                patch.object(app.model_api, "ChatOpenAI") as build:
            page = self.page()
            self.assertTrue(page.chat_input[0].disabled)
            self.assertTrue(any("模型尚未配置" in x.value for x in page.info))
            build.assert_not_called()


class SendPauseTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.model.with_structured_output.side_effect = TimeoutError
        app.st.cache_resource.clear()
        self.addCleanup(app.st.cache_resource.clear)
        change = patch.object(app.model_api, "configured_model", return_value=self.model)
        change.start()
        self.addCleanup(change.stop)

    def page(self):
        page = AppTest.from_file(str(Path(app.__file__)), default_timeout=20).run()
        self.assertFalse(page.exception)
        self.addCleanup(page.session_state["storage"].cleanup)
        return page

    def test_stop_before_planning_survives_new_chat_and_never_replays(self):
        page = self.page()
        page.chat_input[0].set_value("以后不要把拼图的事发给模型。").run()
        self.assertFalse(page.exception)
        self.assertEqual(self.model.mock_calls, [])
        self.assertFalse(page.session_state["history"])
        self.assertIsNone(page.session_state["pending"])
        self.assertFalse((Path(page.session_state["storage"].name) / "memory.sqlite3").exists())
        page.button(key="new_chat").click().run()
        self.assertTrue(page.chat_input[0].disabled)
        self.assertTrue(all(b.disabled for b in page.button if (b.key or "").startswith("topic_")))
        self.assertFalse(self.page().chat_input[0].disabled)
        page.button(key="resume_sending").click().run()
        self.assertFalse(page.chat_input[0].disabled)
        self.assertEqual(self.model.mock_calls, [])
        page.chat_input[0].set_value("周末好。").run()
        self.model.with_structured_output.assert_called_once()
        self.assertFalse(page.session_state["pending"].chat_history)

    def test_refusing_the_attachment_is_not_a_one_message_veto(self):
        page = self.page()
        page.text_area[0].input("小林：周五。")
        next(b for b in page.button if b.label == "导入到当前对话").click().run()
        page.chat_input[0].set_value("请不要把这段聊天记录发给模型。").run()
        page.run()
        self.assertFalse(page.exception)
        self.assertTrue(page.chat_input[0].disabled)
        self.assertFalse(page.session_state["history"])
        self.assertIsNone(page.session_state["pending"])
        page.button(key="resume_sending").click().run()
        self.assertFalse(page.chat_input[0].disabled)
        self.assertEqual(self.model.mock_calls, [])
        page.chat_input[0].set_value("这条别发给 DeepSeek。").run()
        self.assertFalse(page.exception)
        self.assertEqual(self.model.mock_calls, [])
        self.assertFalse(page.session_state["history"])
        self.assertIsNone(page.session_state["pending"])
        page.chat_input[0].set_value("哪一天？").run()
        self.model.with_structured_output.assert_called_once()
        self.assertEqual(self.model.with_structured_output.call_args.args[0].__name__, "ReferenceAnswer")

    def test_single_veto_precedes_attachment_and_does_not_disable_next_turn(self):
        page = self.page()
        page.text_area[0].input("小林：周五。")
        next(b for b in page.button if b.label == "导入到当前对话").click().run()
        page.chat_input[0].set_value("这条别发给模型。我刚在看戏。").run()
        self.assertFalse(page.exception)
        self.assertEqual(self.model.mock_calls, [])
        self.assertFalse(page.session_state["history"])
        self.assertIsNone(page.session_state["pending"])
        page.chat_input[0].set_value("哪一天？").run()
        self.assertEqual(self.model.with_structured_output.call_args.args[0].__name__, "ReferenceAnswer")
        self.assertFalse(page.session_state["pending"].chat_history)
        self.assertTrue(page.session_state["failure"])

        page.button(key="pause_sending").click().run()
        self.assertFalse(page.exception)
        self.assertTrue(page.chat_input[0].disabled)
        self.assertIsNone(page.session_state["pending"])
        page.button(key="resume_sending").click().run()
        self.assertFalse(any(b.key == "retry" for b in page.button))
        self.model.with_structured_output.assert_called_once()
