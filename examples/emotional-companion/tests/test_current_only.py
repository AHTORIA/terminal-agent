"""The current message is still reviewed. No earlier turn or database is needed."""
import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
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

    def test_only_one_explicit_turn_is_private_in_normal_cli(self):
        normal = list(self.replies())
        normal.insert(1, structured("MemoryProposal", {"facts": [], "lookup_terms": []}))
        model = ScriptedModel(messages=iter([*normal, *self.replies(), *normal]))
        prompts = ["之前的拼图，只回收到", "这条不要保存。代号蓝风铃，只回收到", "继续聊天，只回收到", "/exit"]
        with tempfile.TemporaryDirectory() as directory, patch("main.configured_model", return_value=model), \
             patch("builtins.input", side_effect=prompts), redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["--db", str(Path(directory) / "test.db")]), 0)
        self.assertEqual(output.getvalue().count("最终回复：收到"), 3)
        self.assertNotIn("拼图", str(model.requests[4:7]))
        self.assertIn("拼图", str(model.requests[7:]))
        self.assertNotIn("蓝风铃", str(model.requests[7:]))
        self.assertEqual(len(model.requests[-1]["chat_history"]), 2)

    def test_only_a_leading_directive_applies(self):
        for text in ["这条不要保存。代号蓝风铃", "请别记录这一条消息，代号蓝风铃", "本条请勿保存：我明天面试"]:
            self.assertTrue(TurnInput(user_id="u", turn_id="t", user_input=text).temporary)
        for text in ["小林说“这条不要保存”。", "这条不要保存吗？", "这条不用记录在本子上", "这个文件不要保存"]:
            self.assertFalse(TurnInput(user_id="u", turn_id="t", user_input=text).temporary)

    def test_direct_no_save_has_the_same_meaning_in_both_word_orders(self):
        for text in ("这条信息不要记下来。", "不要把这条消息保存。", "请别把这一条存入长期记忆。",
                     "本条消息请不要保存到记忆里。", "请勿记录本条信息。", "这条别存进你的记忆中。"):
            with self.subTest(text=text):
                self.assertTrue(TurnInput(user_id="u", turn_id="t", user_input=text+"你好").temporary)
        for text in ("本条消息不要保存在文件里。", "请不要把这个文件保存到记忆里。",
                     "这条不要记下来吗？", "“这条不要记下来”是啥意思？", "这条不用记录在日历里。"):
            with self.subTest(text=text):
                self.assertFalse(TurnInput(user_id="u", turn_id="t", user_input=text).temporary)

    def test_cli_failure_does_not_offer_to_retry_the_temporary_turn(self):
        prompts = ["这条不要保存。代号蓝风铃", "/retry", "/exit"]
        with patch("main.configured_model"), patch("main.sys.stdin.isatty", return_value=True), \
             patch("main.run_turn", side_effect=TimeoutError) as run, patch("builtins.input", side_effect=prompts), \
             redirect_stdout(io.StringIO()) as output, redirect_stderr(io.StringIO()):
            self.assertEqual(main([]), 0)
        self.assertEqual(run.call_count, 1)
        self.assertIn("当前没有待重试", output.getvalue())
        self.assertNotIn("蓝风铃", output.getvalue())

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
