"""Exercise Echo Studio across fresh Streamlit sessions, replacing only the model."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

import app
from web_profiles import create_profile, profile_root, restore_profile


FACT = "我喜欢拼图"
QUESTION = "我喜欢什么爱好？"


class OfflineDialog:
    def __init__(self):
        self.requests = []

    def invoke(self, messages):
        self.requests.append(json.loads(messages[-1].content))
        return AIMessage(content="我在听。")

    def with_structured_output(self, schema):
        def answer(messages):
            request = json.loads(messages[-1].content)
            self.requests.append(request)
            text = request.get("user_input", "")
            if schema.__name__ == "ResponsePlan":
                return dict(intent="回应", steps=["回应"], tone="平和", personal_fact_query=text == QUESTION)
            if schema.__name__ == "MemoryProposal":
                facts = [{"key": "hobby", "value": text}] if text.startswith("我喜欢") and text != QUESTION else []
                return dict(facts=facts, lookup_terms=["hobby"] if text == QUESTION else [])
            if schema.__name__ == "RecallSelection":
                return dict(index=0, quote=request["records"][0]["value"])
            if schema.__name__ == "DraftAssessment":
                return dict(Fact_Accuracy=10, fact_claims=[], max_characters=None, base_score=92, comments="通过")
            if schema.__name__ == "DraftStatements":
                return dict(kinds=["其他"] * len(request["助手原句"]))
            if schema.__name__ == "TaskScope":
                return dict(standalone=False)
            raise AssertionError(schema.__name__)
        return SimpleNamespace(invoke=answer)


class ProfileTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "echo-profiles"
        env = patch.dict(os.environ, ECHO_PROFILES="1", ECHO_PROFILE_DIR=directory.name, ECHO_DEEP_AUDIT="0",
                         OPENAI_MODEL="offline-profile-test", OPENAI_BASE_URL="http://127.0.0.1:1/v1")
        env.start()
        self.addCleanup(env.stop)
        self.model = OfflineDialog()
        fake = patch.object(app.model_api, "configured_model", return_value=self.model)
        fake.start()
        self.addCleanup(fake.stop)
        # AppTest loads a second copy of app.py under its own module name.
        app.st.cache_resource.clear()
        self.addCleanup(app.st.cache_resource.clear)

    def page(self):
        page = AppTest.from_file(app.__file__, default_timeout=25).run()
        self.assertFalse(page.exception)
        self.addCleanup(self.close_page, page)
        return page

    @staticmethod
    def close_page(page):
        if storage := page.session_state["storage"]:
            storage.cleanup()

    def send(self, page, text):
        page.chat_input[0].set_value(text).run()
        self.assertFalse(page.exception)
        self.assertFalse(page.session_state["failure"], page.session_state["events"])
        return page.session_state["history"][-1].content

    def create(self, page):
        self.assertTrue(page.button(key="profile_create").disabled)
        page.checkbox(key="consent_0").check().run()
        page.button(key="profile_create").click().run()
        self.assertFalse(page.exception)
        code = page.code[0].value
        page.button(key="profile_ack").click().run()
        self.assertFalse(page.code)
        self.assertNotIn(code, str(page.session_state.filtered_state))
        return code

    def unlock(self, page, code):
        page.text_input[0].input(code)
        next(b for b in page.button if b.label == "恢复档案").click().run()
        self.assertFalse(page.exception)

    def test_credentials_are_not_paths_or_network_messages(self):
        self.assertIsNone(profile_root({"ECHO_PROFILES": "false"}))
        first, code = create_profile(self.root)
        second, other = create_profile(self.root)
        self.assertNotEqual(first, second)
        self.assertEqual(first, restore_profile(self.root, code))
        self.assertEqual(second, restore_profile(self.root, other))
        self.assertNotIn(code, str(first))
        for invalid in (first.user_id, first.database.stem, "../" + code, "echo1_" + "a" * 43):
            self.assertIsNone(restore_profile(self.root, invalid))
        self.assertEqual(len(list(self.root.glob("*.sqlite3"))), 2)
        with patch.dict(os.environ, ECHO_PROFILES="0"):
            page = self.page()
            self.assertFalse(page.text_input)
            page.chat_input[0].set_value(code).run()
            self.assertFalse(self.model.requests)

    def test_deep_audit_is_opt_in_and_disabled_profiles_lock(self):
        page = self.page()
        self.create(page)
        self.send(page, "你好")
        self.assertFalse(any("助手原句" in request for request in self.model.requests))
        with patch.dict(os.environ, ECHO_DEEP_AUDIT="1"):
            self.send(page, "你好")
            self.assertTrue(any("助手原句" in request for request in self.model.requests))
        with patch.dict(os.environ, ECHO_PROFILES="0"):
            page.run()
            self.assertIsNone(page.session_state["profile"])
            self.assertFalse(page.session_state["history"])

    def test_private_retry_cannot_fall_back_to_persistent_storage(self):
        page = self.page()
        self.create(page)
        profile = page.session_state["profile"]
        page.toggle(key="pause_memory").set_value(True).run()
        with patch.object(self.model, "invoke", side_effect=TimeoutError):
            page.chat_input[0].set_value(FACT).run()
        self.assertTrue(page.session_state["failure"])
        page.toggle(key="pause_memory").set_value(False).run()
        page.button(key="retry").click().run()
        self.assertFalse(page.session_state["failure"])
        self.assertEqual(page.session_state["private_messages"], {0, 1})
        self.assertFalse(app.management.list_memories(profile.database, profile.user_id))

    def test_two_connections_recall_and_erase_without_copying_chat(self):
        first = self.page()
        self.send(first, "我喜欢画画")
        self.assertFalse(self.root.exists())
        code = self.create(first)
        self.assertFalse(first.session_state["history"])
        profile = first.session_state["profile"]
        self.assertFalse(app.management.list_memories(profile.database, profile.user_id))
        self.send(first, FACT)
        second = self.page()
        self.unlock(second, "echo1_" + "x" * 43)
        self.assertIsNone(second.session_state["profile"])
        self.assertNotIn("拼图", self.send(second, QUESTION))
        self.unlock(second, code)
        self.assertEqual(second.session_state["profile"], profile)
        self.assertNotIn(code, str(second.session_state.filtered_state))
        self.assertFalse(second.session_state["history"])
        self.assertIn("拼图", self.send(second, QUESTION))
        second.toggle(key="inspect_1").set_value(True).run()
        self.assertIn(FACT, second.text[0].value)
        next(b for b in second.button if b.label == "忘记所选轮次").click().run()
        self.assertFalse(second.exception)
        self.assertFalse(second.session_state["history"])
        self.assertFalse(app.management.list_memories(profile.database, profile.user_id))
        first.run()
        self.assertFalse(first.session_state["history"])
        self.model.requests.clear()
        self.assertNotIn("拼图", self.send(first, QUESTION))
        self.assertNotIn("拼图", str(self.model.requests))

    def test_pause_private_turn_and_lock_reset(self):
        page = self.page()
        code = self.create(page)
        profile = page.session_state["profile"]
        self.send(page, FACT)
        page.toggle(key="pause_memory").set_value(True).run()
        self.assertNotIn("拼图", self.send(page, QUESTION))
        self.send(page, "我喜欢热气球")
        page.toggle(key="pause_memory").set_value(False).run()
        self.send(page, "我喜欢打羽球，请不要记住")
        self.assertEqual(page.session_state["private_messages"], set(range(2, 8)))
        self.model.requests.clear()
        self.send(page, "你好")
        for word in ("热气球", "羽球"):
            self.assertNotIn(word, str(self.model.requests))
            self.assertNotIn(word.encode(), profile.database.read_bytes())
        page.toggle(key="inspect_1").set_value(True).run()
        page.toggle(key="care_1_True").set_value(False).run()
        self.assertFalse(app.management.care_enabled(profile.database, profile.user_id))
        self.send(page, "播放帕萨卡利亚")
        page.text_area[0].input("海棠：我今天听了音乐")
        next(b for b in page.button if b.label == "导入到当前对话").click().run()
        self.assertTrue(page.session_state["reference_lines"])
        page.button(key="profile_lock").click().run()
        self.assertIsNone(page.session_state["profile"])
        for key in ("history", "private_messages", "selected_recording", "reference_lines", "events", "pending"):
            self.assertFalse(page.session_state[key])
        self.unlock(page, code)
        epoch = page.session_state["scope_epoch"]
        page.toggle(key=f"inspect_{epoch}").set_value(True).run()
        self.assertFalse(page.toggle(key=f"care_{epoch}_False").value)
        page.checkbox(key=f"confirm_clear_{epoch}").check().run()
        page.button(key="clear_memory").click().run()
        self.assertFalse(page.exception)
        self.assertFalse(app.management.list_memories(profile.database, profile.user_id))
        self.assertNotIn("拼图", self.send(page, QUESTION))
