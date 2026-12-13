"""Synthetic scope tests. Temporary DB and no provider, including actual graph nodes."""
from contextlib import redirect_stdout, redirect_stderr
from datetime import date
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from langgraph.runtime import Runtime
import main
from core import graph, memory, next_private
from core.schema import AgentState, ChatMessage
from test_retry_scope import Offline, PLAN


class NextTurn(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "privacy.db"

    def test_commands(self):
        for phrase in ("不要记住我下一条消息。", "别把我下一句话归档。", "下一条别存。",
                       "下一条消息请不要保存。", "麻烦下 一条消息别\u200b记。", "请勿记录下一段话",
                       "Do NOT save my next message.", "please don’t retain the next turn",
                       "My next message must not be recorded"):
            self.assertTrue(next_private.requested(phrase), phrase)
        for phrase in ("请不要记住这一条。", "下一条聊天消息会保存吗？", "翻译“下一句别存”。",
                       "Do not forget my next message.", "她说「别记住下一句」。"):
            self.assertFalse(next_private.requested(phrase), phrase)

    def test_generation_is_scoped_and_single_use(self):
        self.assertIsNone(next_private.current(self.path, "p"))
        self.assertFalse(self.path.exists())
        first = next_private.arm(self.path, "p")
        self.assertIsNone(next_private.current(self.path, "q"))
        second = next_private.arm(self.path, "p")
        self.assertFalse(next_private.finish(self.path, "p", first))
        self.assertFalse(next_private.finish(self.path, "q", second))
        self.assertEqual(second, next_private.current(self.path, "p"))
        self.assertTrue(next_private.finish(self.path, "p", second))
        self.assertFalse(next_private.finish(self.path, "p", second))

    def test_flag_suppresses_history_pending_hash_memory_and_care(self):
        text = "我喜欢沙雕。"
        state = AgentState(user_id="p", turn_id="guard", user_input=text, off_record=True, plan=PLAN,
            chat_history=[ChatMessage(role="user", content="旧事实")])
        model = Offline([("hobby", text)])
        ctx = graph.PlannerContext(model, self.path)
        self.assertEqual(graph._visible_history(state, ctx), [])
        runtime = Runtime(context=ctx)
        graph.planner_node(state, runtime)
        self.assertEqual(memory.process_memory_turn(state, model, self.path, date(2026,1,1)),
                         dict(extracted_memories=[], retrieved_memories=[]))
        self.assertEqual(graph.proactive_check(state, runtime), dict(stored_turn=False, care_task=None))
        self.assertEqual(model.calls, ["ResponsePlan"])
        self.assertFalse(self.path.exists())

    def cli(self, sequence, action):
        output = StringIO()
        with patch("builtins.input", side_effect=sequence), patch("sys.stdin.isatty", return_value=True), \
                patch.object(main, "configured_model", return_value=Offline()), \
                patch.object(main, "run_turn", side_effect=action), \
                redirect_stdout(output), redirect_stderr(StringIO()):
            rc = main.main(["--user-id", "p", "--db", str(self.path), "--trace", "--show-memory"])
        self.assertEqual(rc, 0)
        return output.getvalue()

    def test_restart_and_retry_no_history_trace_or_hash(self):
        seen = []
        def action(g, ctx, turn, show, trace):
            seen.append((turn, show, trace))
            if len(seen) == 1:
                raise TimeoutError()
            return "已经听到"
        cmd = "下一条消息请不要保存。"
        self.assertIn(next_private.ACK, self.cli([cmd,"/exit"], action))
        self.assertFalse(seen)
        output = self.cli(["/memory", "我喜欢七叶风车", "/retry", "嗨", "继续", "/exit"], action)
        self.assertIn(next_private.NOTICE, output)
        self.assertEqual(seen[0], seen[1])
        self.assertTrue(seen[0][0].off_record)
        self.assertEqual(seen[0][1:], (False, False))
        self.assertFalse(seen[2][0].off_record)
        self.assertEqual(seen[2][1:], (True, True))
        self.assertFalse(seen[2][0].chat_history)
        self.assertEqual([x.content for x in seen[3][0].chat_history], ["嗨", "已经听到"])
        self.assertIsNone(next_private.current(self.path, "p"))

    def test_no_delivery_has_no_consumption(self):
        self.cli(["下一条别存。", "嗨", "/exit"], lambda *args: None)
        self.assertTrue(next_private.current(self.path, "p"))


if __name__ == "__main__":
    unittest.main()
