"""Local-only CLI controls must work even with no model configured."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import main as cli


class CLIControls(unittest.TestCase):
    def test_management_does_not_load_a_model(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "notes.db"
            output = StringIO()
            with patch.object(cli, "configured_model", side_effect=AssertionError("unexpected model")), \
                    patch("builtins.input", side_effect=["/memory", "请忘记我的地址", "请修改我的记忆",
                          "please forget that I shared an event", "echo1_" + "x" * 43, "/edit missing 更正",
                          "/forget missing", "/exit"]), redirect_stdout(output):
                self.assertEqual(cli.main(["--db", str(path), "--user-id", "sample"]), 0)
            self.assertNotIn("x" * 43, output.getvalue())
            self.assertNotIn("shared an event", output.getvalue())
            self.assertIn("/edit 来源轮次", output.getvalue())
            self.assertIn("/forget 来源轮次", output.getvalue())
            self.assertFalse(path.exists())

    def test_edit_replaces_source_scope_and_drops_chat_context(self):
        histories = []
        def answer(graph, context, turn, show, trace):
            histories.append((len(turn.chat_history), show, trace))
            return "好"

        with TemporaryDirectory() as folder:
            path = Path(folder) / "notes.db"
            with patch.object(cli, "configured_model", return_value=None), \
                    patch.object(cli, "build_graph", return_value=None), patch.object(cli, "run_turn", answer), \
                    patch.object(cli, "correct_memory", return_value="substitute") as edit, \
                    patch("builtins.input", side_effect=["今天好", "继续", "/edit id123 我养了一株薄荷",
                          "接着聊", "隐私模式 我先说一句", "/exit"]), redirect_stdout(StringIO()):
                self.assertEqual(cli.main(["--db", str(path), "--user-id", "actor", "--show-memory", "--trace"]), 0)
            self.assertEqual(histories, [(0, True, True), (2, True, True), (0, True, True), (0, False, False)])
            edit.assert_called_once_with(path, "actor", "id123", "我养了一株薄荷")

    def test_embedded_quoted_control_cannot_erase_data(self):
        with patch.object(cli, "forget", side_effect=AssertionError("unexpected deletion")):
            self.assertIsNone(cli.manage("他对我说“忘记我的住址”。", Path("unused"), "sample"))
            with redirect_stdout(StringIO()):
                self.assertTrue(cli.manage("请帮我删除我的个人信息。", Path("unused"), "sample"))
                self.assertFalse(cli.manage("/forget", Path("unused"), "sample"))


if __name__ == "__main__":
    unittest.main()
