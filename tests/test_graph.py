import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from core.graph import build_graph
from core.llm_client import LLMClient, ModelFailure
from core.memory import MemoryStore
from core.schema import AgentState, Preference


class GraphRegressionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = MemoryStore(Path(temp.name) / "prefs.sqlite3")
        self.model = Mock(spec=LLMClient)
        self.graph = build_graph(self.model, self.store)
        self.old = Preference(key="reply_length", quote="我喜欢短回复")

    def test_restart_correction_and_replay(self):
        self.assertEqual(self.store.update([self.old])[0], 1)
        reopened = MemoryStore(self.store.path)
        self.assertEqual(reopened.read(), [self.old])
        self.assertEqual(reopened.update([self.old])[0], 0)
        revised = Preference(key="reply_length", quote="我现在更喜欢详细回答")
        self.assertEqual(reopened.update([revised]), (1, [revised]))

    def test_invalid_json_keeps_old_context_and_critic_revision(self):
        self.store.update([self.old])
        self.model.chat.side_effect = ["给出建议", "invalid json", "初稿", '{"answer":"定稿"}']
        result = self.graph.invoke(AgentState(user_text="有什么建议？"))
        request = json.loads(self.model.chat.call_args_list[2].args[1])
        self.assertEqual(request["preferences"], [self.old.quote])
        self.assertTrue(result["reviewed"])
        self.assertEqual(result["answer"], "定稿")

    def test_unquoted_extraction_and_critic_timeout(self):
        bad = '{"preferences":[{"key":"drink","quote":"我爱喝咖啡"}]}'
        self.model.chat.side_effect = ["回应感受", bad, "辛苦了。", ModelFailure("请求超时")]
        result = self.graph.invoke(AgentState(user_text="今天很累"))
        self.assertEqual(self.store.read(), [])
        self.assertEqual(result["answer"], "辛苦了。")
        self.assertFalse(result["reviewed"])
        self.assertIn("复核未完成", result["status"])

    def test_executor_failure_ends_turn_without_critic(self):
        self.model.chat.side_effect = ["解释", '{"preferences":[]}', ModelFailure("HTTP 429")]
        result = self.graph.invoke(AgentState(user_text="解释一下"))
        self.assertEqual(result["error"], "HTTP 429")
        self.assertFalse(result.get("answer"))
        self.assertEqual(self.model.chat.call_count, 3)

    def test_storage_failure_still_generates_reply(self):
        self.store.path.mkdir()
        self.model.chat.side_effect = ["直接回答", "草稿", '{"answer":"最终回复"}']
        result = self.graph.invoke(AgentState(user_text="你好"))
        self.assertEqual(result["answer"], "最终回复")
        self.assertEqual(self.model.chat.call_count, 3)

    def test_mood_and_recall_question_cannot_overwrite_preference(self):
        self.store.update([self.old])
        for text in ["我今天很累", "你记得我喜欢什么样的回答吗？"]:
            wrong = json.dumps({"preferences": [{"key": "reply_length", "quote": text}]})
            self.model.chat.side_effect = ["回应", wrong, "初稿", '{"answer":"回复"}']
            self.graph.invoke(AgentState(user_text=text))
            self.assertEqual(self.store.read(), [self.old])
