"""Check current, next, history-only and complete send restrictions."""
import io
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import main
from core import episode_book, management, model_pause, next_private, reuse_scope
from core.schema import DataConflict


class SendPermissions(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "toy.sqlite"

    def test_intent(self):
        for line in ("这条别发给模型。", "不要把这句话交给大模型。", "本条不要发送给 AI"):
            with self.subTest(line=line):
                self.assertEqual(model_pause.request(line), "once")
        for line in ("以后不要把纸船的事发给模型。", "别给模型发我的信息", "之前的记录请不要转给第三方接口。",
                     "暂停使用模型", "do not send this to the model",
                     "不要再把这条笔记交给本地模型"):
            with self.subTest(line=line):
                self.assertEqual(model_pause.request(line), "hold")
        for line in ("这条不保留", "不要给我建议", "模型今天没回应", "她说“别发给模型”"):
            self.assertFalse(model_pause.request(line))

    def test_model_hold_uses_one_opaque_generation_and_no_inferred_resume(self):
        model_pause.set_state(self.db, "alpha", "")
        receipt = model_pause.current(self.db, "alpha")
        rev = management.get_revision(self.db, "alpha")
        self.assertTrue(receipt)
        self.assertFalse(model_pause.current(self.db, "beta"))
        self.assertFalse(model_pause.isolated(receipt))
        with self.assertRaises(DataConflict):
            model_pause.set_state(self.db, "alpha", rev, history_only=True)
        model_pause.set_state(self.db, "alpha", rev)
        second = model_pause.current(self.db, "alpha")
        self.assertNotEqual(second, receipt)
        for stale, code in ((rev, second), (management.get_revision(self.db, "alpha"), receipt)):
            with self.assertRaises(DataConflict):
                model_pause.set_state(self.db, "alpha", stale, resume=code)
        self.assertEqual(model_pause.current(self.db, "alpha"), second)
        management.forget(self.db, "alpha")
        self.assertEqual(model_pause.current(self.db, "alpha"), second)
        model_pause.set_state(self.db, "alpha", management.get_revision(self.db, "alpha"), resume=second)
        self.assertIsNone(model_pause.current(self.db, "alpha"))

    def test_private_scope(self):
        for line in ("这条和接下来的一条都别保存。", "下一条免记", "下一句免存", "接下来这条请不要记"):
            self.assertTrue(next_private.requested(line), line)
        for line in ("这条不保留。", "不保留这条。", "别保留我的这句话"):
            self.assertTrue(management.private_turn(line), line)
        for line in ("今天我保留意见。", "这条不保留意见。", "这条不保存，下一条恢复正常。"):
            self.assertFalse(next_private.requested(line))
        self.assertFalse(reuse_scope.isolate("这件事我不保留意见。"))

    def test_indirect_report_with_actual_and_reported_restrictions(self):
        reported = "同事说，以后别再提纸船，我怎么回？"
        self.assertFalse(model_pause.past_veto(reported))
        self.assertFalse(episode_book.previous_veto(reported))
        self.assertTrue(episode_book.previous_veto(reported + "另外，我撤回你使用之前聊天内容的许可。"))
        self.assertTrue(episode_book.previous_veto("我不允许你再转述我之前说的那句话。"))
        self.assertTrue(episode_book.previous_veto("以后别再提纸船的事，下一条也别存。"))

    def run_cli(self, lines, sink):
        def delivered(graph, ctx, turn, memories, trace):
            sink.append((turn.user_input, turn.off_record, len(turn.chat_history)))
            return "在听。"

        with patch("builtins.input", side_effect=[*lines, "/exit"]), \
                patch.object(main, "configured_model", return_value=object()), \
                patch.object(main, "build_graph", return_value=object()), \
                patch.object(main, "run_turn", side_effect=delivered), redirect_stdout(io.StringIO()) as buf:
            code = main.main(["--db", str(self.db), "--user-id", "test"])
        self.assertEqual(code, 0)
        return buf.getvalue()

    def test_cli_stop_is_persistent_and_separate_from_talk(self):
        sent = []
        self.run_cli(["以后不要把纸船的事发给模型。", "明天放晴。", "恢复吧"], sent)
        self.run_cli(["早啊", "/memory", "/retry"], sent)
        self.assertFalse(sent)
        self.assertNotIn("纸船".encode(), self.db.read_bytes())
        self.run_cli(["/resume confirm", "下雨了"], sent)
        self.assertEqual(sent, [("下雨了", False, 0)])

    def test_cli_private_next_and_history_are_distinct(self):
        sent = []
        self.run_cli(["花开了", "这条别发给模型", "接下来的一条也别保存", "桂花树开花了", "晴了"], sent)
        self.assertEqual(sent, [("花开了", False, 0), ("桂花树开花了", True, 0), ("晴了", False, 2)])
        self.run_cli(["我撤回你使用之前聊天内容的许可。", "说点新鲜的。"], sent)
        self.run_cli(["走一会儿", "/resume confirm", "回来了"], sent)
        self.assertEqual(sent[-3:], [("说点新鲜的。", True, 0), ("走一会儿", True, 0), ("回来了", False, 0)])


if __name__ == "__main__":
    unittest.main()
