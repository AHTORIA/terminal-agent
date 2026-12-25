"""Exercise both sides of the attachment toggle through Echo Studio."""
import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

import app


class ReferenceScopeTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.fail_on = None
        model = Mock()
        model.invoke.return_value = AIMessage(content="收到")
        model.with_structured_output.side_effect = lambda schema: Mock(
            invoke=lambda messages: self.respond(schema.__name__, json.loads(messages[-1].content))
        )
        # AppTest runs the page as __main__, with separate caches from imported app.
        app.st.cache_resource.clear()
        self.addCleanup(app.st.cache_resource.clear)
        configured = patch.object(app.model_api, "configured_model", return_value=model)
        configured.start()
        self.addCleanup(configured.stop)
        self.page = AppTest.from_file(str(Path(app.__file__)), default_timeout=20).run()
        self.assertFalse(self.page.exception)
        self.addCleanup(self.page.session_state["storage"].cleanup)

    def respond(self, name, payload):
        self.calls.append((name, payload))
        if self.fail_on == name:
            raise TimeoutError
        return {
            "ResponsePlan": dict(intent="回应", tone="平和", steps=["确认"]),
            "MemoryProposal": dict(facts=[], lookup_terms=[]),
            "DraftAssessment": dict(base_score=90, comments="通过", Fact_Accuracy=10,
                                    max_characters=None, fact_claims=[]),
            "ReferenceAnswer": dict(answer="周五", citations=[dict(line=1, quote="周五")]),
            "ReferenceReview": dict(supported=True),
        }[name]

    def attach(self, label):
        self.page.text_area[0].input(f"{label}：周五。")
        next(b for b in self.page.button if b.label == "导入到当前对话").click().run()
        self.assertFalse(self.page.exception)

    def send(self, text):
        self.page.chat_input[0].set_value(text).run()
        self.assertFalse(self.page.exception)
        self.assertEqual(bool(self.page.session_state["failure"]), bool(self.fail_on))

    def test_each_attachment_sees_only_its_own_exchanges_in_both_model_calls(self):
        self.send("普通甲，只回收到")
        self.attach("甲")
        self.send("第一次问记录")
        self.page.toggle[0].set_value(False).run()
        self.send("普通乙，只回收到")
        self.page.toggle[0].set_value(True).run()
        self.send("再问同一份")
        self.page.button(key="remove_reference").click().run()
        self.attach("乙")
        self.send("问新记录")

        for schema in ("ReferenceAnswer", "ReferenceReview"):
            chats = [p["recent_chat"] for name, p in self.calls if name == schema]
            self.assertEqual(chats, [[], [{"role": "user", "content": "第一次问记录"},
                                         {"role": "assistant", "content": "周五\n\n〔1〕甲：「周五」"}], []])
        plans = [p["chat_history"] for name, p in self.calls if name == "ResponsePlan"]
        self.assertEqual(plans, [[], [{"role": "user", "content": "普通甲，只回收到"},
                                     {"role": "assistant", "content": "收到"}]])

    def test_reference_player_turn_does_not_enter_personal_history(self):
        self.attach("甲")
        self.send("播放《只在附件里提到的曲子》")
        self.page.button(key="remove_reference").click().run()
        self.send("普通聊天，只回收到")
        self.assertEqual(next(p for n, p in self.calls if n == "ResponsePlan")["chat_history"], [])

    def test_replay_does_not_copy_a_reference_selection_into_personal_chat(self):
        self.attach("甲")
        self.send("播放《帕萨卡利亚》")
        self.send("再放一遍")
        self.assertIn("帕萨卡利亚", self.page.session_state["history"][-1].content)
        self.page.toggle[0].set_value(False).run()
        self.send("再放一遍")
        self.assertIsNone(self.page.session_state["selected_recording"])
        self.assertEqual(self.calls, [])

    def test_retry_cannot_switch_between_reference_and_personal_memory(self):
        self.attach("甲")
        for enabled, schema in ((True, "ReferenceAnswer"), (False, "ResponsePlan")):
            self.page.toggle[0].set_value(enabled).run()
            self.fail_on = schema
            self.send("失败后重试，只回收到")
            before = len(self.calls)
            self.fail_on = None
            self.page.toggle[0].set_value(not enabled).run()
            self.assertFalse(any(b.key == "retry" and not b.disabled for b in self.page.button))
            self.assertEqual(len(self.calls), before)
            self.assertFalse((Path(self.page.session_state["storage"].name) / "memory.sqlite3").exists())
            self.page.toggle[0].set_value(enabled).run()
            self.page.button(key="retry").click().run()
            self.assertFalse(self.page.exception)
            self.assertFalse(self.page.session_state["failure"])
            self.assertEqual(self.calls[before], self.calls[before - 1])
