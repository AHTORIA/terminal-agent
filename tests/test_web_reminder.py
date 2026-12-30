"""Click the actual built-in prompt and require a real SQLite mock-tool receipt."""
import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

import app


class WebReminderTests(unittest.TestCase):
    def test_shortcut_reaches_the_same_reviewed_reminder_as_a_typed_request(self):
        args = {"time": "明天早上九点", "task": "散步"}
        model = Mock()
        results = {
            "ResponsePlan": dict(intent="提醒", tone="自然", steps=["确认"]),
            "MemoryProposal": dict(facts=[], lookup_terms=[]),
            "DraftAssessment": dict(base_score=99, Fact_Accuracy=10, comments="通过", max_characters=None, fact_claims=[]),
        }
        model.with_structured_output.side_effect = lambda schema: Mock(
            invoke=Mock(return_value=results[schema.__name__]))
        model.invoke.return_value = AIMessage(content="好的。")
        model.bind_tools.return_value.invoke.return_value = AIMessage(
            content="", tool_calls=[dict(name="set_reminder", args=args, id="call")])
        with patch.object(app.model_api, "configured_model", return_value=model):
            # AppTest runs the page under a different module name. Clear both
            # resource caches so later page tests cannot reuse this fake model.
            app.st.cache_resource.clear()
            self.addCleanup(app.st.cache_resource.clear)
            page = AppTest.from_file(str(Path(app.__file__)), default_timeout=20).run()
            self.addCleanup(page.session_state["storage"].cleanup)
            next(b for b in page.button if b.label == "记个提醒").click().run()
            self.assertFalse(page.exception)
            self.assertFalse(page.session_state["failure"])
            path = Path(page.session_state["storage"].name) / "memory.sqlite3"
            with closing(sqlite3.connect(path)) as db:
                saved = db.execute("SELECT receipt FROM companion_tools WHERE name='set_reminder'").fetchall()
            self.assertEqual(len(saved), 1)
            receipt = json.loads(saved[0][0])
            self.assertEqual(receipt["arguments"], args)
            self.assertEqual(page.session_state["history"][-1].content, receipt["result"])
            self.assertIn("模拟", receipt["result"])
            model.bind_tools.assert_called_once()

            model.reset_mock()
            page.chat_input[0].set_value("请在08:00提醒我带门卡。还是不要提醒我了。").run()
            self.assertFalse(page.exception)
            self.assertEqual(page.session_state["history"][-1].content, "好的，本次不设置提醒。")
            model.with_structured_output.assert_not_called()
            model.bind_tools.assert_not_called()
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(db.execute("SELECT receipt FROM companion_tools").fetchall(), saved)
                self.assertEqual(db.execute("SELECT count(*) FROM memory_turns").fetchone(), (1,))

            model.reset_mock()
            page.chat_input[0].set_value("明天25:75提醒我带包。").run()
            self.assertFalse(page.exception)
            self.assertFalse(page.session_state["failure"])
            reply = page.session_state["history"][-1].content
            self.assertIn("提醒未设置", reply)
            self.assertNotIn("25:75", reply)
            model.bind_tools.assert_not_called()
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM companion_tools").fetchone(), (1,))
