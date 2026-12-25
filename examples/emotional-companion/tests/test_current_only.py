"""The current message is still reviewed. No earlier turn or database is needed."""
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from core.graph import PlannerContext, build_graph
from core.schema import ChatMessage, ResponsePlan, TurnInput
from main import main
from test_critic_routes import ScriptedModel, structured


class CurrentOnlyTests(unittest.TestCase):
    plan = ResponsePlan(intent="回应", tone="自然", steps=["按要求确认"])

    def replies(self):
        yield structured("ResponsePlan", self.plan.model_dump())
        yield "收到"
        yield structured("DraftAssessment", {"base_score": 95, "max_characters": None, "comments": "通过"})

    def test_every_model_input_omits_history_and_skips_storage(self):
        model = ScriptedModel(messages=self.replies())
        history = [ChatMessage(role="user", content="前一条消息"), ChatMessage(role="assistant", content="旧回答")]
        turn = TurnInput(user_id="a", turn_id="current", user_input="我明天面试，只回收到", chat_history=history)
        with patch("sqlite3.connect", side_effect=AssertionError("storage accessed")):
            result = build_graph().invoke(turn, context=PlannerContext(model, current_only=True))
        self.assertEqual(result["final_response"], "收到")
        self.assertEqual(len(model.requests), 3)
        self.assertEqual(turn.chat_history, history)
        for payload in model.requests:
            self.assertEqual(payload["user_input"], turn.user_input)
            self.assertEqual(payload["chat_history"], [])
            self.assertFalse(payload.get("retrieved_memories"))
            self.assertFalse(payload.get("extracted_memories"))

    def test_cli_does_not_create_a_database_or_reuse_the_first_message(self):
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "new" / "memory.db"
            model = ScriptedModel(messages=iter([*self.replies(), *self.replies()]))
            prompts = ["第一条，只回收到", "第二条，只回收到", "/exit"]
            with patch("main.configured_model", return_value=model), patch("builtins.input", side_effect=prompts), \
                 redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(["--current-only", "--db", str(db)]), 0)
            self.assertEqual(output.getvalue().count("最终回复：收到"), 2)
            self.assertFalse(db.parent.exists())
            self.assertNotIn("第一条", str(model.requests[3:]))

    def test_private_reminder_never_opens_the_tool_store(self):
        model = ScriptedModel(messages=iter([
            structured("ResponsePlan", self.plan.model_dump()),
            "逐条独立对话中无法设置提醒。",
            structured("DraftAssessment", {"base_score": 95, "max_characters": None, "comments": "通过"}),
        ]))
        turn = TurnInput(user_id="a", turn_id="t", user_input="请在08:00提醒我带笔。")
        with patch("sqlite3.connect", side_effect=AssertionError("storage accessed")), \
             patch("core.graph.tool_draft", side_effect=AssertionError("tool invoked")):
            result = build_graph().invoke(turn, context=PlannerContext(model, current_only=True))
        self.assertIn("无法设置提醒", result["final_response"])
