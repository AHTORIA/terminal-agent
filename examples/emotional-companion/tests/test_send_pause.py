import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import main
from core.send_control import request


class CliPauseTests(unittest.TestCase):
    def test_direct_vetoes_and_quoted_speech(self):
        for text in ("请先暂停向模型发送消息", "以后这条也不要发给模型", "请别再调用大模型",
                     "我撤回你使用之前聊天内容的许可。", "这条别发给模型。暂停向模型发送。",
                     "Never send my history to the model", "/pause 不要继续", "请不要把旧记录发给 AI"):
            with self.subTest(text=text):
                self.assertEqual(request(text), "pause")
        for text in ("这一条请不要发给模型", "本轮不要调用模型。", "Don't send this message to the model."):
            self.assertEqual(request(text), "skip")
        for text in ("帮我翻译「不要发给模型」", "他说“这条别发给模型”是什么意思？", "别人的想法发给模型好吗？",
                     "不要忘记提醒我。模型叫什么？", "我想了解 /pause 用法"):
            self.assertIsNone(request(text))

    def test_source_scope_and_named_destinations(self):
        for text in ("请不要把这段聊天记录发给模型。", "不要把这段对话发给 AI", "请别把附件发给 DeepSeek。",
                     "请勿将这份文件发送至 OpenAI。", "这条记录不要发给大语言模型。",
                     "请别把附件发给“DeepSeek”。", "不要把这段“聊天记录”发给模型。", "Never share my history with ChatGPT."):
            with self.subTest(text=text):
                self.assertEqual(request(text), "pause")
        for text in ("这段话不要发给模型。", "这一条别发给 Qwen。", "Don't send this message to DeepSeek.",
                     "这条消息请勿上传到 OpenAI。", "请别把这条发给「模型」。", "本轮不要调用模型。另一段聊天记录里提过。"):
            with self.subTest(text=text):
                self.assertEqual(request(text), "skip")
        for text in ("他说“这段对话不要传给 DeepSeek”是什么意思？", "把这个文件发给模型好不好？",
                     "请别把消息发给同学。你知道 Qwen 吗？"):
            with self.subTest(text=text):
                self.assertIsNone(request(text))

    def test_veto_has_no_length_cutoff_and_uses_a_whole_recipient(self):
        long_body = "合成内容" * 100
        for text in (f"这条请不要将{long_body}发送给外部大模型。",
                     f"Do not send this message {long_body} to an AI please.",
                     "这一条请别发给『模型』。", "请别把本条分享给‘DeepSeek’。",
                     "本条不要传给在线服务器。", "不要将这条发给“外部 AI”。", "这条不要发给任何大模型。",
                     "Don't send this message about item 1.2 to the model.", "这条不发给模型。",
                     "Don't send this message to 'AI'.", "Don't share this message with the ‘model’."):
            with self.subTest(text=text):
                self.assertEqual(request(text), "skip")
        for text in ("请勿向远程模型发送。", "别把这段聊天记录发给『AI』。",
                     "不要把记录发给第三方模型。", "请停止把附件分享给模型。", "别再向云端上传。",
                     "不要把附件发给其他任何模型。", "不要往模型发送消息。"):
            with self.subTest(text=text):
                self.assertEqual(request(text), "pause")
        for text in ("别把这条发给 Aiden。", "Don't send this message to Aileen.",
                     "我特别想发给模型。", "分别发给模型和同事是什么意思？",
                     "别担心，我发给模型就好。", "帮我翻译『这条别发给模型』。",
                     "别忘了把这个发给模型。", "请不要忘记把图片发给AI。",
                     "帮我翻译 '这条别发给模型'。", "对方写的‘不要把附件交给 AI’是什么意思？"):
            with self.subTest(text=text):
                self.assertIsNone(request(text))

    def test_direct_long_veto_never_reaches_the_model(self):
        private = "本条请不要把" + "人工样例" * 100 + "发给外部模型"
        messages = [private, "正常交谈", "请不要把这段聊天记录交给第三方模型。", "仍在暂停", "/exit"]
        with patch.object(main, "configured_model"), patch("builtins.input", side_effect=messages), \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
             patch.object(main, "run_turn", return_value="收到") as run:
            self.assertEqual(main.main(["--user-id", "local"]), 0)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args.args[2].user_input, "正常交谈")
        self.assertEqual(run.call_args.args[2].chat_history, [])

    def test_commands_and_messages_while_paused_stay_local_even_with_trace(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        db = Path(directory.name) / "local.sqlite3"
        messages = ["/pause", "隐藏甲", "/retry", "恢复", "隐藏乙", "/resume confirm",
                    "这条别发给模型。隐藏丙", "不要再把消息发送到云端", "隐藏丁", "/exit"]
        model = Mock()
        model.with_structured_output.side_effect = TimeoutError
        output = io.StringIO()
        with patch.object(main, "configured_model", return_value=model), patch("builtins.input", side_effect=messages), \
             redirect_stdout(output), redirect_stderr(output):
            result = main.main(["--user-id", "local", "--db", str(db), "--show-memory", "--trace"])
        self.assertEqual(model.mock_calls, [])
        self.assertEqual(result, 0)
        self.assertFalse(db.exists())
        self.assertNotIn("隐藏", output.getvalue())

    def test_pause_discards_failed_retry_without_erasing_successful_history(self):
        messages = ["甲", "未完成", "/pause", "/retry", "/resume confirm", "/retry", "乙", "/exit"]
        with patch.object(main, "configured_model"), patch("builtins.input", side_effect=messages), \
             patch.object(main.sys.stdin, "isatty", return_value=True), \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
             patch.object(main, "run_turn", side_effect=["收到", TimeoutError(), "好"]) as run:
            self.assertEqual(main.main(["--user-id", "local"]), 0)
        turns = [c.args[2] for c in run.call_args_list]
        self.assertEqual([t.user_input for t in turns], ["甲", "未完成", "乙"])
        self.assertEqual([m.content for m in turns[-1].chat_history], ["甲", "收到"])
