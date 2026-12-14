"""Exercise Echo Studio across fresh Streamlit sessions, replacing only the model."""
import hashlib
import json
import os
import secrets
import tempfile
import time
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


class ModelConfigurationTests(unittest.TestCase):
    def test_configuration_without_network_keeps_local_hosts_alias_and_remote_auth(self):
        resolve = app.model_api.resolve
        for endpoint in ("http://localhost:1", "http://127.0.0.1:1/v1", "http://[::1]:1/v1"):
            config = resolve({"OPENAI_MODEL": " test-only ", "OPENAI_API_BASE": endpoint})
            self.assertEqual((config.name, config.base_url, config.api_key), ("test-only", endpoint, "local-no-auth"))
        for bad in ({}, {"OPENAI_MODEL": "dummy"}, {"OPENAI_MODEL": "dummy", "OPENAI_BASE_URL": "https://localhost.example.invalid"}):
            with self.assertRaises(ValueError):
                resolve(bad)
        config = resolve({"OPENAI_MODEL": "test-only", "OPENAI_API_KEY": "synthetic-placeholder",
                          "OPENAI_BASE_URL": "https://api.deepseek.com/v1", "OPENAI_API_BASE": "http://localhost:1"})
        self.assertTrue(config.deepseek)
        self.assertNotIn("synthetic-placeholder", repr(config))


class ProfileTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "echo-profiles"
        env = patch.dict(os.environ, ECHO_PROFILES="1", ECHO_PROFILE_DIR=directory.name, ECHO_DEEP_AUDIT="0",
                         OPENAI_MODEL="offline-profile-test", OPENAI_API_KEY="", OPENAI_API_BASE="",
                         OPENAI_BASE_URL="http://127.0.0.1:1/v1")
        env.start()
        self.addCleanup(env.stop)
        blank_secrets = patch.object(app.st, "secrets", {})
        blank_secrets.start()
        self.addCleanup(blank_secrets.stop)
        self.model = OfflineDialog()
        fake = patch.object(app.model_api, "configured_model", return_value=self.model)
        self.factory = fake.start()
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
        if "transient" in page.session_state:
            page.session_state["transient"].close()
        if storage := page.session_state["storage"]:
            storage.cleanup()

    def send(self, page, text):
        page.chat_input[0].set_value(text).run()
        self.assertFalse(page.exception)
        self.assertFalse(page.session_state["failure"], page.session_state["events"])
        return page.session_state["history"][-1].content

    def create(self, page):
        self.assertTrue(page.button(key="profile_create").disabled)
        epoch = page.session_state["scope_epoch"]
        page.checkbox(key=f"consent_{epoch}").check().run()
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

    def test_stop_send_persists_across_unlock_and_a_stale_tab(self):
        page, other = self.page(), self.page()
        code = self.create(page)
        self.send(page, FACT)
        self.unlock(other, code)
        self.model.requests.clear()
        # An old page may still be displaying a send box.
        phrase = "以后不要把拼图的事发给模型。"
        page.chat_input[0].set_value(phrase).run()
        self.assertFalse(page.exception)
        self.assertTrue(any("已暂停向模型发送" in v.value for v in page.warning))
        # AppTest retains the submitted chat widget for one delta after rerun.
        page.run()
        self.assertFalse(page.chat_input)
        self.assertFalse(self.model.requests)
        self.assertNotIn(phrase, str(page.session_state["history"]))
        other.chat_input[0].set_value("今天想做个手工。").run()
        self.assertFalse(other.exception)
        self.assertFalse(self.model.requests)
        fresh = self.page()
        self.unlock(fresh, code)
        self.assertFalse(fresh.chat_input)
        resume = next(b for b in fresh.button if b.label.startswith("恢复正常对话"))
        resume.click().run()
        self.assertFalse(fresh.exception)
        self.assertFalse(self.model.requests)
        self.assertTrue(fresh.chat_input)
        self.send(fresh, QUESTION)
        self.assertIn(FACT, str(self.model.requests))
        self.assertNotIn(phrase, str(self.model.requests))

    def test_stop_button_is_user_scoped_and_works_without_a_request(self):
        left, right = self.page(), self.page()
        self.create(left)
        self.create(right)
        next(b for b in left.button if b.label == "暂停向模型发送").click().run()
        self.assertFalse(left.exception)
        self.assertFalse(left.chat_input)
        self.assertFalse(self.model.requests)
        self.send(right, "周末好。")
        self.assertTrue(self.model.requests)
        left.run()
        self.assertFalse(left.chat_input)

    def test_one_refusal_does_not_hide_future_messages_or_retain_declined_content(self):
        page = self.page()
        self.create(page)
        self.send(page, FACT)
        self.model.requests.clear()
        self.assertIn("没有发给模型", self.send(page, "这条别发给模型。我刚在看戏。"))
        self.assertFalse(self.model.requests)
        self.send(page, "我喜欢蓝莓。这条不保留。")
        self.assertIn("蓝莓", str(self.model.requests))
        self.model.requests.clear()
        self.send(page, QUESTION)
        payload = str(self.model.requests)
        self.assertIn(FACT, payload)
        self.assertNotIn("蓝莓", payload)
        self.assertNotIn("看戏", payload)

    def test_revoke_prior_contents_keeps_current_chat_available_without_recall(self):
        page = self.page()
        code = self.create(page)
        self.send(page, FACT)
        self.model.requests.clear()
        self.assertIn("停用", self.send(page, "我撤回你使用之前聊天内容的许可。"))
        self.assertFalse(self.model.requests)
        other = self.page()
        self.unlock(other, code)
        self.send(other, "我喜欢向日葵。")
        self.model.requests.clear()
        self.send(other, QUESTION)
        self.assertTrue(self.model.requests)
        self.assertNotIn("拼图", str(self.model.requests))
        self.assertNotIn("向日葵", str(self.model.requests))
        self.assertFalse(other.get("file_uploader"))

    def test_combined_privacy_and_future_message_do_not_revoke_unrelated_history(self):
        page = self.page()
        code = self.create(page)
        self.send(page, FACT)
        self.model.requests.clear()
        self.send(page, "我喜欢小船。这条和接下来的一条都别保存。")
        self.assertFalse(self.model.requests)
        other = self.page()
        self.unlock(other, code)
        self.send(other, "我喜欢做甜点。")
        self.assertNotIn("拼图", str(self.model.requests))
        self.model.requests.clear()
        self.send(other, QUESTION)
        evidence = str(self.model.requests)
        self.assertIn(FACT, evidence)
        self.assertNotIn("小船", evidence)
        self.assertNotIn("甜点", evidence)

    def test_local_quote_opt_in_restore_hold_resume_and_block_remote(self):
        with patch.dict(os.environ, ECHO_LOCAL="1", OPENAI_MODEL="echo-qwen", ECHO_BOOK_ENCODER=""):
            page = self.page()
            page.checkbox(key="quotes_0").check().run()
            code = self.create(page)
            profile = page.session_state["profile"]
            self.assertTrue(app.book.enrolled(profile.database, profile.user_id))
            self.send(page, "蓝花瓷砖是我替姐姐挑的。")
            self.assertNotIn("蓝花瓷砖".encode(), profile.database.read_bytes())
            second = self.page()
            self.unlock(second, code)
            self.model.requests.clear()
            self.send(second, "又看见那块蓝花瓷砖了。")
            self.assertIn("蓝花瓷砖是我", str(self.model.requests[0]["user_quotes"]))
            second.toggle(key="inspect_1").set_value(True).run()
            second.button(key="hold_1").click().run()
            self.assertFalse(second.exception)
            self.assertEqual(second.session_state["history"], [])
            rows = app.management.list_memories(profile.database, profile.user_id)
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(r["status"] == "paused" for r in rows))
            second.toggle(key="inspect_2").set_value(True).run()
            selector = second.selectbox(key="origin_2")
            selector.select(rows[1]["source_turn_id"]).run()
            second.button(key=f"allow_2_{rows[1]['source_turn_id']}").click().run()
            statuses = [x["status"] for x in app.management.list_memories(profile.database, profile.user_id)]
            self.assertEqual(statuses, ["paused", "history"])
            self.model.requests.clear()
            second.chat_input[0].set_value("请忘记我的记忆").run()
            self.assertFalse(second.exception)
            self.assertFalse(self.model.requests)
            self.assertTrue(all(r["status"]=="paused" for r in
                                app.management.list_memories(profile.database, profile.user_id)))
        blocked = self.page()
        self.unlock(blocked, code)
        self.assertTrue(any("仅支持本机" in w.value for w in blocked.warning))
        self.assertTrue(not blocked.chat_input or blocked.chat_input[0].disabled)

    def test_local_quote_mixed_veto_and_current_privacy_without_model(self):
        with patch.dict(os.environ, ECHO_LOCAL="1", OPENAI_MODEL="echo-qwen", ECHO_BOOK_ENCODER=""):
            page = self.page()
            page.checkbox(key="quotes_0").check().run()
            self.create(page)
            profile = page.session_state["profile"]
            for rule in ("刚才说的事请停止引用，也不要保存我现在这句话。",
                         "以后别再引用我刚才说的事。这一条也别写进记忆。",
                         "这句不留存。另外，之前那条原话请暂停引用。"):
                self.send(page, "我的童年住在荞麦坡。")
                self.model.requests.clear()
                self.assertEqual(self.send(page, rule + "今天想说绣花鞋。"), app.book.PAUSED)
                self.assertFalse(self.model.requests)
                self.assertEqual(page.session_state["private_messages"], {0, 1})
                self.assertNotIn("quote_selection", page.session_state)
                rows = app.management.list_memories(profile.database, profile.user_id)
                self.assertNotIn("绣花鞋", str(rows))
                self.assertTrue(all(row["status"]=="paused" for row in rows))
                self.send(page, "说到我小时候住的地方。")
                page.button(key="new_chat").click().run()
                self.send(page, "想听你说说小时候的家。")
                self.assertNotIn("荞麦坡", str(self.model.requests))
                self.assertNotIn("绣花鞋", str(self.model.requests))

    def test_local_quote_private_retry_after_durable_failure(self):
        with patch.dict(os.environ, ECHO_LOCAL="1", OPENAI_MODEL="echo-qwen", ECHO_BOOK_ENCODER=""):
            page = self.page()
            page.checkbox(key="quotes_0").check().run()
            self.create(page)
            profile = page.session_state["profile"]
            self.send(page, "我喜欢坐帆船。")
            with patch.object(self.model, "invoke", side_effect=TimeoutError("draft")):
                page.chat_input[0].set_value("我的帆船取名叫三棱星。").run()
            self.assertTrue(page.session_state["failure"])
            self.assertTrue(any("初次生成" in x.value for x in page.info))
            active = lambda: {r["value"] for r in app.management.list_memories(profile.database, profile.user_id)
                              if r["status"] == "history"}
            self.assertEqual(len(active()), 2)
            page.toggle(key="pause_memory").set_value(True).run()
            page.button(key="retry").click().run()
            self.assertFalse(page.exception)
            self.assertFalse(page.session_state["failure"])
            self.assertEqual(active(), {"我喜欢坐帆船。"})
            self.assertEqual(page.session_state["private_messages"], {0, 1})
            self.model.requests.clear()
            page.toggle(key="pause_memory").set_value(False).run()
            page.button(key="new_chat").click().run()
            self.send(page, "聊聊我的帆船。")
            self.assertNotIn("三棱星", str(self.model.requests))
            self.assertIn("我喜欢坐帆船", str(self.model.requests))

    def test_local_quote_control_combination_survives_restore(self):
        with patch.dict(os.environ, ECHO_LOCAL="1", OPENAI_MODEL="echo-qwen", ECHO_BOOK_ENCODER=""):
            page = self.page()
            page.checkbox(key="quotes_0").check().run()
            code = self.create(page)
            self.send(page, "我开始在灯影剧团拉琴了。")
            self.model.requests.clear()
            msg = "下一条消息不要保存，之前讲的事往后请停止引用。"
            self.assertEqual(self.send(page, msg), app.book.PAUSED + app.next_private.ACK)
            self.assertFalse(self.model.requests)
            other = self.page()
            self.unlock(other, code)
            self.assertIn(app.next_private.NOTICE, [x.value for x in other.info])
            self.send(other, "我在锦绣街摆摊。")
            self.model.requests.clear()
            self.send(other, "河边的剧团附近能不能摆摊？")
            self.assertNotIn("灯影", str(self.model.requests))
            self.assertNotIn("锦绣", str(self.model.requests))
            self.send(other, "朋友对我说下一条消息不要保存，我应该怎么回复？")
            self.assertNotIn(app.next_private.NOTICE, [x.value for x in other.info])

    def test_local_quote_resubmit_private_after_failure_is_not_a_second_authorization(self):
        with patch.dict(os.environ, ECHO_LOCAL="1", OPENAI_MODEL="echo-qwen", ECHO_BOOK_ENCODER=""):
            page = self.page()
            page.checkbox(key="quotes_0").check().run()
            self.create(page)
            for prefix in ("", "这一条别留存。"):
                page.toggle(key="pause_memory").set_value(False).run()
                msg = "我的船上刻了一朵木兰花。"
                with patch.object(self.model, "invoke", side_effect=TimeoutError("draft")):
                    page.chat_input[0].set_value(msg).run()
                self.assertTrue(page.session_state["failure"])
                self.assertTrue(any(b.key.startswith("withdraw_") for b in page.button if b.key))
                if not prefix:
                    page.toggle(key="pause_memory").set_value(True).run()
                self.send(page, prefix+msg)
                self.model.requests.clear()
                page.toggle(key="pause_memory").set_value(False).run()
                page.button(key="new_chat").click().run()
                self.send(page, "有点怀念坐船的日子。")
                self.assertNotIn("木兰花", str(self.model.requests))

    def test_local_quote_manual_consent_resets_across_submit_chat_and_reopen(self):
        with patch.dict(os.environ, ECHO_LOCAL="1", OPENAI_MODEL="echo-qwen", ECHO_BOOK_ENCODER=""):
            page = self.page()
            page.checkbox(key="quotes_0").check().run()
            page.checkbox(key="strict_quotes_0").check().run()
            self.assertFalse(page.checkbox(key="quotes_0").value)
            self.assertTrue(page.checkbox(key="quotes_0").disabled)
            code = self.create(page)
            profile = page.session_state["profile"]
            def approve(p):
                return next(n for n in p.checkbox if (n.key or "").startswith("authorize_"))
            def eligible():
                return [r["value"] for r in app.management.list_memories(profile.database, profile.user_id)
                        if r["status"]=="history"]
            self.assertFalse(approve(page).value)
            self.send(page, "我在杉林街练习快板。")
            self.assertFalse(eligible())
            approve(page).check().run()
            self.model.requests.clear()
            self.send(page, "我在杏花村练习快板。")
            self.assertNotIn("杉林街", str(self.model.requests))
            self.assertEqual(eligible(), ["我在杏花村练习快板。"])
            self.assertFalse(approve(page).value)
            self.model.requests.clear()
            self.send(page, "我在源田路学快板。")
            self.assertNotIn("杏花村", str(self.model.requests))
            self.assertFalse([b for b in page.button if (b.key or "").startswith("withdraw_")])
            self.assertEqual(len(eligible()), 1)
            approve(page).check().run()
            page.button(key="new_chat").click().run()
            self.assertFalse(approve(page).value)
            other = self.page()
            self.unlock(other, code)
            self.assertFalse(approve(other).value)
            approve(other).check().run()
            self.model.requests.clear()
            self.send(other, "还想说说快板练习的事。")
            self.assertIn("杏花村", str(self.model.requests))
            self.assertNotIn("源田路", str(self.model.requests))
            next(b for b in other.button if (b.key or "").startswith("withdraw_")).click().run()
            self.assertFalse(other.exception)
            self.assertEqual(eligible(), ["我在杏花村练习快板。"])
            self.assertFalse(other.session_state["history"])

    def test_local_quote_clear_cannot_return_to_automatic_extraction_or_remote_access(self):
        for opt in ("strict_quotes_0", "quotes_0"):
            with self.subTest(mode=opt), patch.dict(os.environ, ECHO_LOCAL="1", OPENAI_MODEL="echo-qwen",
                                                   ECHO_BOOK_ENCODER=""):
                page = self.page()
                page.checkbox(key=opt).check().run()
                code = self.create(page)
                if opt.startswith("strict"):
                    next(w for w in page.checkbox if (w.key or "").startswith("authorize_")).check().run()
                self.send(page, "以前学过法语。")
                profile = page.session_state["profile"]
                self.assertTrue(app.management.list_memories(profile.database, profile.user_id))
                epoch = page.session_state["scope_epoch"]
                page.toggle(key=f"inspect_{epoch}").set_value(True).run()
                page.checkbox(key=f"confirm_clear_{epoch}").check().run()
                page.button(key="clear_memory").click().run()
                self.assertFalse(page.exception)
                self.assertTrue(app.book.manual(profile.database, profile.user_id))
                self.assertFalse(next(w for w in page.checkbox if (w.key or "").startswith("authorize_")).value)
                self.send(page, "以后请叫我树影。")
                self.assertFalse(app.management.list_memories(profile.database, profile.user_id))
                other = self.page()
                self.unlock(other, code)
                self.model.requests.clear()
                self.send(other, "还记得我吗？")
                self.assertNotIn("树影", str(self.model.requests))
                self.assertNotIn("法语", str(self.model.requests))
                self.assertFalse(app.management.list_memories(profile.database, profile.user_id))
            remote = self.page()
            self.unlock(remote, code)
            self.assertTrue(not remote.chat_input or remote.chat_input[0].disabled)

    def test_local_quote_explicit_last_source_stops_without_other_topic(self):
        with patch.dict(os.environ, ECHO_LOCAL="1", OPENAI_MODEL="echo-qwen", ECHO_BOOK_ENCODER=""):
            page = self.page()
            page.checkbox(key="quotes_0").check().run()
            code = self.create(page)
            profile = page.session_state["profile"]
            self.send(page, "我的合唱团叫小白帆。")
            self.send(page, "花店隔壁有间书店叫望川。")
            self.model.requests.clear()
            self.assertEqual(self.send(page, "请暂停引用上一条原话。"), app.book.LAST_PAUSED)
            self.assertFalse(self.model.requests)
            rows = app.management.list_memories(profile.database, profile.user_id)
            self.assertEqual([r["status"] for r in rows], ["paused","history"])
            self.assertTrue(all("望川" not in m.content for m in page.session_state["history"]))
            other = self.page()
            self.unlock(other, code)
            self.send(other, "聊起了我的合唱团。")
            self.assertIn("小白帆", str(self.model.requests))
            self.assertNotIn("望川", str(self.model.requests))

    def test_local_quote_selection_is_private_until_revealed(self):
        with patch.dict(os.environ, ECHO_LOCAL="1", OPENAI_MODEL="echo-qwen", ECHO_BOOK_ENCODER=""):
            page = self.page()
            page.checkbox(key="quotes_0").check().run()
            self.create(page)
            self.send(page, "我买的琉璃花窗要送表姐。")
            page.button(key="new_chat").click().run()
            self.send(page, "又见到琉璃花窗了。")
            profile = page.session_state["profile"]
            sources = page.session_state["quote_selection"]
            self.assertEqual(len(sources[1]), 1)
            self.assertNotIn("表姐", str(sources))
            self.assertFalse(any("表姐" in x.value for x in page.text))
            page.toggle(key="sources_"+sources[0]).set_value(True).run()
            self.assertTrue(any("表姐" in x.value for x in page.text))
            page.button(key=f"quiet_{sources[0]}_0").click().run()
            self.assertFalse(page.exception)
            self.assertNotIn("quote_selection", page.session_state)
            self.assertFalse(page.session_state["history"])
            rows = app.management.list_memories(profile.database, profile.user_id)
            self.assertEqual([r["status"] for r in rows], ["history","paused"])
            self.model.requests.clear()
            self.send(page, "那扇琉璃花窗让我想起不少事。")
            self.assertNotIn("表姐", str(self.model.requests))

    def test_loopback_guard_is_exact(self):
        for url in ("https://127.0.0.1/v1","http://127.0.0.1.evil.invalid:91/v1",
                    "http://admin@127.0.0.1:91/v1","http://127.0.0.1:91/v1?follow=1",
                    "http://127.0.0.1:66000/v1","http://127.0.0.1:0/v1","http://localhost:91/v1"):
            self.assertFalse(app.model_api.local_target(dict(OPENAI_MODEL="echo-qwen",OPENAI_BASE_URL=url)))
        self.assertTrue(app.model_api.local_target(dict(OPENAI_MODEL="echo-qwen",
                                                      OPENAI_BASE_URL="http://127.0.0.1:91/v1")))

    def open_prefs(self,page):
        epoch = page.session_state["scope_epoch"]
        if not page.toggle(key=f"prefs_{epoch}").value:
            page.toggle(key=f"prefs_{epoch}").set_value(True).run()
        self.assertFalse(page.exception)

    @staticmethod
    def pref_widget(widgets, suffix):
        return next(w for w in widgets if (w.key or "").startswith("prefs_") and w.key.endswith(suffix))

    def pref_name(self,page,name,period):
        self.open_prefs(page)
        self.pref_widget(page.text_input,"_value").input(name)
        self.pref_widget(page.selectbox,"_period").select(period)
        next(b for b in page.button if b.label=="保存偏好").click().run()
        self.assertFalse(page.exception)

    def test_preference_form_no_model_and_expiry_schedule(self):
        page = self.page()
        self.pref_name(page,"小墨","default")
        self.assertTrue(page.success)
        self.pref_name(page,"竹影","today")
        body = "\n".join(x.value for x in page.markdown)
        self.assertIn("竹影",body)
        self.assertIn("小墨",body)
        self.assertIn("到期后",body)
        self.assertFalse(page.session_state["history"])
        self.pref_widget(page.selectbox,"_op").select("undo_timed").run()
        next(b for b in page.button if b.label=="确认撤回").click().run()
        self.assertFalse(page.exception)
        body = "\n".join(x.value for x in page.markdown)
        self.assertIn("小墨",body)
        self.assertNotIn("竹影",body)
        self.pref_widget(page.selectbox,"_op").select("clear").run()
        next(b for b in page.button if b.label=="确认清除").click().run()
        self.assertIn("小墨","\n".join(x.value for x in page.markdown))
        self.pref_widget(page.checkbox,"_confirm").check()
        next(b for b in page.button if b.label=="确认清除").click().run()
        self.assertFalse(page.exception)
        self.assertNotIn("小墨","\n".join(x.value for x in page.markdown))
        self.assertFalse(self.model.requests)
        self.factory.assert_not_called()

    def test_preference_form_vault_reopen_and_stale_callback(self):
        first = self.page()
        token = self.create(first)
        self.pref_name(first,"青衣","default")
        self.assertTrue(first.success)
        another = self.page()
        self.unlock(another,token)
        self.assertNotIn("青衣","\n".join(x.value for x in another.markdown))
        self.open_prefs(another)
        self.assertIn("青衣","\n".join(x.value for x in another.markdown))
        self.pref_name(first,"山岚","default")
        self.pref_name(another,"不应写入","today")
        profile = first.session_state["profile"]
        snap = app.preferences.read(profile.database,profile.user_id)
        self.assertEqual(snap.current("name").value,"山岚")
        self.assertNotIn("山岚".encode(),profile.database.path.read_bytes())
        first.button(key="profile_lock").click().run()
        self.assertFalse(first.exception)
        self.assertNotIn("山岚","\n".join(x.value for x in first.markdown))
        self.assertNotIn("山岚",str(first.session_state.filtered_state))
        self.assertFalse(self.model.requests)

    def test_preference_form_expired_session_cannot_commit(self):
        page = self.page()
        self.create(page)
        self.open_prefs(page)
        profile = page.session_state["profile"]
        page.session_state["profile_last"] = time.monotonic()-app.PROFILE_IDLE_SECONDS-1
        self.pref_name(page,"鸢尾","2h")
        self.assertIsNone(page.session_state["profile"])
        self.assertIsNone(app.preferences.read(profile.database,profile.user_id).current("name"))
        self.assertFalse(self.model.requests)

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

    def test_missing_configuration_keeps_profile_controls_without_building_a_client(self):
        for model, endpoint in (("", "http://127.0.0.1:1/v1"), ("fake", "https://example.invalid/v1")):
            with self.subTest(model=model), patch.dict(os.environ, OPENAI_MODEL=model, OPENAI_BASE_URL=endpoint):
                page = self.page()
                self.assertTrue(page.chat_input[0].disabled)
                self.assertIn("模型尚未配置", str([notice.value for notice in page.info]))
                code = self.create(page)
                page.button(key="profile_lock").click().run()
                self.unlock(page, code)
                self.assertTrue(page.session_state["profile"])
        self.factory.assert_not_called()

    def test_client_is_deferred_for_music_and_profiles_then_cached_for_conversations(self):
        page = self.page()
        code = self.create(page)
        self.send(page, "播放帕萨卡利亚")
        page.button(key="new_chat").click().run()
        page.button(key="profile_lock").click().run()
        self.unlock(page, code)
        self.factory.assert_not_called()
        self.send(page, FACT)
        self.send(page, "你好")
        self.factory.assert_called_once()
        epoch = page.session_state["scope_epoch"]
        page.toggle(key=f"inspect_{epoch}").set_value(True).run()
        page.checkbox(key=f"confirm_clear_{epoch}").check().run()
        page.button(key="clear_memory").click().run()
        page.button(key="profile_lock").click().run()
        self.assertNotEqual(code, self.create(page))
        self.send(page, "你好")
        self.factory.assert_called_once()
        with patch.dict(os.environ, OPENAI_MODEL="different-offline-model"):
            self.send(page, "你好")
        self.assertEqual(self.factory.call_count, 2)
        self.assertEqual(self.factory.call_args.args[0]["OPENAI_MODEL"], "different-offline-model")

    def test_stale_retry_does_not_reach_a_model_or_future_history(self):
        left, right = self.page(), self.page()
        self.unlock(right, self.create(left))
        profile = left.session_state["profile"]
        for i, stage in enumerate(("client", "plan", "write")):
            old = f"我喜欢合成旧条目{i}"
            current = f"我喜欢合成新条目{i}"
            if stage == "client":
                context = patch.object(app.model_api, "configured_model", side_effect=TimeoutError("client"))
            elif stage == "plan":
                context = patch.object(self.model, "with_structured_output", side_effect=TimeoutError("plan"))
            else:
                context = patch.object(self.model, "invoke", side_effect=TimeoutError("writer"))
            with context:
                left.chat_input[0].set_value(old).run()
            self.assertFalse(left.exception)
            self.assertTrue(left.session_state["failure"])
            self.send(right, current)
            n = self.factory.call_count
            self.model.requests.clear()
            left.button(key="retry").click().run()
            self.assertFalse(left.exception)
            self.assertFalse(left.session_state["pending"])
            self.assertFalse(left.session_state["failure"])
            self.assertEqual(self.factory.call_count, n)
            self.assertFalse(self.model.requests)
            self.assertTrue(any("旧请求已取消" in notice.value for notice in left.info))
            self.assertNotIn(old, repr(left.session_state["history"]))
            active = [r["value"] for r in app.management.list_memories(profile.database, profile.user_id)
                      if r["status"] == "current"]
            self.assertEqual(active, [current])
            self.send(left, "你好。")
            self.assertNotIn(old, repr(self.model.requests))

    def test_first_turn_auth_error_remains_actionable_and_retryable(self):
        import httpx

        request = httpx.Request("POST", "https://example.invalid/v1")
        error = app.APIStatusError("synthetic-hidden-detail",
                                   response=httpx.Response(401, request=request), body=None)
        self.factory.side_effect = [error, self.model]
        page = self.page()
        self.factory.assert_not_called()
        page.chat_input[0].set_value("你好").run()
        self.assertFalse(page.exception)
        self.assertIn("未接受 API 密钥", page.session_state["failure"])
        self.assertNotIn("synthetic-hidden-detail", str(page.session_state.filtered_state))
        self.assertFalse(page.session_state["history"])
        page.button(key="retry").click().run()
        self.assertFalse(page.exception)
        self.assertFalse(page.session_state["failure"])
        self.assertEqual(len(page.session_state["history"]), 2)
        self.assertEqual(self.factory.call_count, 2)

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

    def test_next_private_across_restore_and_back_to_normal(self):
        page = self.page()
        code = self.create(page)
        self.send(page, FACT)
        self.model.requests.clear()
        self.assertEqual(self.send(page, "下一条消息请不要保存。"), app.next_private.ACK)
        self.assertFalse(self.model.requests)
        second = self.page()
        self.unlock(second, code)
        self.assertIn(app.next_private.NOTICE, [n.value for n in second.info])
        hidden = "我喜欢七叶风车"
        self.send(second, hidden)
        self.assertEqual(second.session_state["private_messages"], {0, 1})
        self.assertNotIn(FACT, json.dumps(self.model.requests, ensure_ascii=False))
        self.model.requests.clear()
        self.send(second, "你好。")
        self.assertNotIn(hidden, json.dumps(self.model.requests, ensure_ascii=False))
        third = self.page()
        self.unlock(third, code)
        self.assertNotIn(app.next_private.NOTICE, [n.value for n in third.info])
        self.assertIn(FACT, self.send(third, QUESTION))
        self.assertNotIn(hidden, json.dumps(self.model.requests, ensure_ascii=False))
        self.send(third, "我喜欢冰雕")
        self.assertIn("冰雕", self.send(third, QUESTION))

    def test_deferred_guard_failed_retry_and_other_page_rearming(self):
        page = self.page()
        code = self.create(page)
        profile = page.session_state["profile"]
        self.send(page, "别把我下一句话归档。")
        with patch.object(self.model, "invoke", side_effect=TimeoutError):
            page.chat_input[0].set_value(FACT).run()
        self.assertTrue(page.session_state["pending_private"])
        self.assertTrue(page.session_state["pending"].off_record)
        first = app.next_private.current(profile.database, profile.user_id)
        self.assertTrue(first)
        second = self.page()
        self.unlock(second, code)
        self.send(second, "Please do not remember my next message.")
        new = app.next_private.current(profile.database, profile.user_id)
        self.assertNotEqual(first, new)
        page.button(key="retry").click().run()
        self.assertFalse(page.exception)
        self.assertFalse(page.session_state["failure"])
        self.assertEqual(new, app.next_private.current(profile.database, profile.user_id))
        self.send(second, "我喜欢秋叶。")
        self.assertFalse(app.next_private.current(profile.database, profile.user_id))
        self.assertFalse(app.management.list_memories(profile.database, profile.user_id))

    def test_next_private_visible_promise_survives_another_page_and_reset(self):
        page = self.page()
        code = self.create(page)
        profile = page.session_state["profile"]
        self.send(page, "下一条别存。")
        page.button(key="new_chat").click().run()
        self.assertIn(app.next_private.NOTICE, [n.value for n in page.info])
        second = self.page()
        self.unlock(second, code)
        self.send(second, FACT)
        self.assertIsNone(app.next_private.current(profile.database, profile.user_id))
        # A still-displayed notice is a promise even when a different page
        # just consumed the same latch.
        self.send(page, "我喜欢水彩")
        self.assertFalse(app.management.list_memories(profile.database, profile.user_id))
        self.assertEqual(page.session_state["private_messages"], {0, 1})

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

    def test_failed_reference_question_cannot_be_promoted_on_retry(self):
        page = self.page()
        self.create(page)
        profile = page.session_state["profile"]
        page.text_area[0].input("同学甲：这是个虚构的爱好。")
        next(b for b in page.button if b.label == "导入到当前对话").click().run()
        with patch("web_transcript.answer_with_transcript", side_effect=TimeoutError("synthetic")):
            page.chat_input[0].set_value(FACT).run()
        self.assertTrue(page.session_state["failure"])
        reference_key = next(t.key for t in page.toggle if t.label.startswith("参考已导入"))
        page.toggle(key=reference_key).set_value(False).run()
        self.assertTrue(page.button(key="retry").disabled)
        # AppTest can set a disabled button. Validate in the handler as well.
        page.button(key="retry").click().run()
        self.assertFalse(page.exception)
        self.assertFalse(self.model.requests)
        self.assertFalse(app.management.list_memories(profile.database, profile.user_id))
        page.toggle(key=reference_key).set_value(True).run()
        with patch("web_transcript.answer_with_transcript", return_value="虚构的回答") as reply:
            page.button(key="retry").click().run()
            reply.assert_called_once()
        self.assertFalse(page.session_state["failure"])
        page.toggle(key=reference_key).set_value(False).run()
        self.send(page, "你好")
        self.assertNotIn("拼图", str(self.model.requests))
        self.assertNotIn("虚构的回答", str(self.model.requests))
        self.assertFalse(app.management.list_memories(profile.database, profile.user_id))

    def test_line_wrapped_code_and_management_never_sent_or_stored(self):
        page = self.page()
        code = self.create(page)
        profile = page.session_state["profile"]
        wrapped = code[:22] + "\n\u200b" + code[22:]
        page.chat_input[0].set_value("我喜欢收藏" + wrapped).run()
        self.assertFalse(page.exception)
        self.assertFalse(page.session_state["history"])
        self.assertFalse(page.session_state["pending"])
        page.text_area[0].input("甲：" + wrapped)
        next(b for b in page.button if b.label == "导入到当前对话").click().run()
        self.assertFalse(page.session_state["reference_lines"])
        self.assertEqual(page.text_area[0].value, "")
        self.assertIn("恢复码", str([w.value for w in page.warning]))
        page.chat_input[0].set_value("我喜欢登山，请删除我提到的拼图").run()
        self.assertEqual(page.session_state["manage_action"], "forget")
        self.assertFalse(self.model.requests)
        self.assertFalse(app.management.list_memories(profile.database, profile.user_id))
        page.button(key="profile_lock").click().run()
        self.assertNotIn(wrapped, str(page.session_state.filtered_state))
        self.assertNotIn("登山", str(page.session_state.filtered_state))

    def test_clear_consent_expires_with_displayed_snapshot_or_new_chat(self):
        page = self.page()
        self.create(page)
        profile = page.session_state["profile"]
        self.send(page, FACT)
        page.toggle(key="inspect_1").set_value(True).run()
        page.checkbox(key="confirm_clear_1").check().run()
        self.assertFalse(page.button(key="clear_memory").disabled)
        self.send(page, "我喜欢折纸")
        self.assertTrue(page.button(key="clear_memory").disabled)
        self.assertFalse(page.checkbox(key="confirm_clear_1").value)
        page.checkbox(key="confirm_clear_1").check().run()
        page.button(key="new_chat").click().run()
        self.assertTrue(page.button(key="clear_memory").disabled)
        self.assertEqual(len(app.management.list_memories(profile.database, profile.user_id)), 2)

    def test_same_source_new_receipt_is_not_the_confirmed_snapshot(self):
        from contextlib import closing

        page = self.page()
        self.create(page)
        profile = page.session_state["profile"]
        self.send(page, FACT)
        page.toggle(key="inspect_1").set_value(True).run()
        source = app.management.list_memories(profile.database, profile.user_id)[0]["source_turn_id"]
        with closing(profile.database.connect()) as db, db:
            db.execute("INSERT INTO companion_tools VALUES(?,?,?,?)",
                       (profile.user_id, source, "play_music", "{}"))
        next(b for b in page.button if b.label == "忘记所选轮次").click().run()
        self.assertFalse(page.exception)
        self.assertIn("重新确认", str([e.value for e in page.warning]))
        self.assertEqual(len(app.management.list_memories(profile.database, profile.user_id)), 2)

    def test_identity_drift_or_disabled_server_cancels_old_callbacks(self):
        page = self.page()
        code = self.create(page)
        profile = page.session_state["profile"]
        self.send(page, FACT)
        page.toggle(key="inspect_1").set_value(True).run()
        page.session_state["visitor"] = "stale-test-identity"
        next(b for b in page.button if b.label == "忘记所选轮次").click().run()
        self.assertIsNone(page.session_state["profile"])
        self.assertFalse(page.session_state["history"])
        self.unlock(page, code)
        epoch = page.session_state["scope_epoch"]
        page.toggle(key=f"inspect_{epoch}").set_value(True).run()
        page.text_input[0].input("我喜欢风筝")
        with patch.dict(os.environ, ECHO_PROFILES="0"):
            next(b for b in page.button if b.label == "保存修正并移除原文").click().run()
        self.assertFalse(page.exception)
        self.assertIsNone(page.session_state["profile"])
        self.assertEqual(app.management.list_memories(profile.database, profile.user_id)[0]["value"], FACT)
        self.assertNotIn("风筝", str(page.session_state.filtered_state))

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

    def test_private_turn_has_no_active_profile_revision_after_care_changed(self):
        page = self.page()
        self.create(page)
        profile = page.session_state["profile"]
        self.send(page, FACT)
        page.toggle(key="inspect_1").set_value(True).run()
        page.toggle(key="care_1_True").set_value(False).run()
        self.assertTrue(page.session_state["revision"])
        page.toggle(key="pause_memory").set_value(True).run()
        self.model.requests.clear()
        self.assertEqual(self.send(page,"我喜欢轻舟。"),"我在听。")
        self.assertGreaterEqual(len(self.model.requests),3)
        self.assertNotIn("拼图",str(self.model.requests))
        self.assertNotIn("轻舟",str(app.management.list_memories(profile.database,profile.user_id)))
        page.toggle(key="pause_memory").set_value(False).run()
        self.model.requests.clear()
        self.send(page,"你好")
        self.assertNotIn("轻舟",str(self.model.requests))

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

    def test_edit_and_forget_are_confirmed_before_any_model_call(self):
        page = self.page()
        code = self.create(page)
        first = page.session_state["profile"]
        self.send(page, FACT)
        self.model.requests.clear()
        page.chat_input[0].set_value("请修改一条记忆").run()
        self.assertFalse(self.model.requests)
        self.assertEqual(page.session_state["manage_action"], "edit")
        self.assertEqual(app.management.list_memories(first.database, first.user_id)[0]["value"], FACT)
        for quote in (code, "我喜欢象棋"):
            page.text_input[0].input(quote)
            next(b for b in page.button if b.label == "保存修正并移除原文").click().run()
            self.assertFalse(page.exception)
            self.assertNotIn(code, str(page.session_state.filtered_state))
            self.assertFalse(self.model.requests)
        self.assertFalse(page.session_state["history"])
        self.assertIn("象棋", self.send(page, QUESTION))
        self.assertNotIn("拼图", str(self.model.requests))
        self.model.requests.clear()
        page.chat_input[0].set_value("请忘记我的爱好").run()
        self.assertEqual(page.session_state["manage_action"], "forget")
        next(b for b in page.button if b.label == "取消操作").click().run()
        self.assertTrue(app.management.list_memories(first.database, first.user_id))
        page.chat_input[0].set_value("清空我的记忆").run()
        next(b for b in page.button if b.label == "忘记所选轮次").click().run()
        self.assertFalse(self.model.requests)
        self.assertFalse(app.management.list_memories(first.database, first.user_id))
        self.assertFalse(page.session_state["history"])
        self.assertNotIn("象棋", self.send(page, QUESTION))

    def test_stale_clear_and_idle_callback_cannot_mutate_current_profile(self):
        page = self.page()
        code = self.create(page)
        profile = page.session_state["profile"]
        self.send(page, FACT)
        other = self.page()
        self.unlock(other, code)
        page.toggle(key="inspect_1").set_value(True).run()
        page.checkbox(key="confirm_clear_1").check().run()
        self.send(other, "我喜欢集邮")
        page.button(key="clear_memory").click().run()
        self.assertFalse(page.exception)
        self.assertIn("重新确认", str([e.value for e in page.warning]))
        self.assertEqual(len(app.management.list_memories(profile.database, profile.user_id)), 2)
        epoch = page.session_state["scope_epoch"]
        page.toggle(key=f"inspect_{epoch}").set_value(True).run()
        page.checkbox(key=f"confirm_clear_{epoch}").check().run()
        page.session_state["profile_last"] = time.monotonic() - app.PROFILE_IDLE_SECONDS - 1
        page.button(key="clear_memory").click().run()
        self.assertFalse(page.exception)
        self.assertIsNone(page.session_state["profile"])
        self.assertFalse(page.session_state["history"])
        self.assertEqual(len(app.management.list_memories(profile.database, profile.user_id)), 2)

    def test_two_users_new_chat_and_reload_are_distinct(self):
        first = self.page()
        self.send(first, "我喜欢绘画")
        self.assertFalse(list(Path(first.session_state["storage"].name).iterdir()))
        first.button(key="new_chat").click().run()
        self.assertIn("绘画", self.send(first, QUESTION))
        code = self.create(first)
        self.send(first, FACT)
        first.button(key="new_chat").click().run()
        self.assertIn("拼图", self.send(first, QUESTION))
        second = self.page()
        self.assertIsNone(second.session_state["profile"])
        self.assertNotIn("拼图", self.send(second, QUESTION))
        another_code = self.create(second)
        self.send(second, "我喜欢合唱")
        second.button(key="profile_lock").click().run()
        bad = "echo2_" + secrets.token_urlsafe(32)
        self.unlock(second, bad)
        self.assertNotIn(bad, str(second.session_state.filtered_state))
        self.unlock(second, code)
        self.model.requests.clear()
        self.assertIn("拼图", self.send(second, QUESTION))
        self.assertNotIn("合唱", str(self.model.requests))
        self.assertNotIn("绘画", str(self.model.requests))
        self.assertNotIn(code, str(self.model.requests))
        second.button(key="profile_lock").click().run()
        self.unlock(second, another_code)
        self.assertIn("合唱", self.send(second, QUESTION))

    def test_legacy_requires_consent_and_recovers_encrypted_copy(self):
        code = "echo1_" + secrets.token_urlsafe(32)
        db_hash = hashlib.sha256(f"db/{code}".encode("ascii")).hexdigest()
        uid = hashlib.sha256(f"user/{code}".encode("ascii")).hexdigest()
        legacy = self.root / (db_hash + ".sqlite3")
        app.management.set_care_enabled(legacy, uid, False)
        old = legacy.read_bytes()
        page = self.page()
        self.unlock(page, code)
        self.assertIsNone(page.session_state["profile"])
        next(c for c in page.checkbox if c.label.startswith("若为旧版")).check()
        self.unlock(page, code)
        profile = page.session_state["profile"]
        self.assertTrue(profile.plaintext_remains)
        self.assertFalse(app.management.care_enabled(profile.database, uid))
        self.send(page, FACT)
        self.assertEqual(legacy.read_bytes(), old)
        self.assertNotIn(FACT.encode(), profile.database.read_bytes())
        page.button(key="profile_lock").click().run()
        self.unlock(page, code)
        self.assertIn("拼图", self.send(page, QUESTION))
        self.assertIn("明文", str([w.value for w in page.warning]))

    def test_storage_error_during_callback_hides_sensitive_details(self):
        page = self.page()
        code = self.create(page)
        self.send(page, FACT)
        page.toggle(key="inspect_1").set_value(True).run()
        with patch.object(app.management, "forget", side_effect=OSError("synthetic " + code)):
            next(b for b in page.button if b.label == "忘记所选轮次").click().run()
        self.assertFalse(page.exception)
        self.assertNotIn(code, str([w.value for w in page.warning]))
        self.assertIn("档案正忙", str([w.value for w in page.warning]))
        self.assertTrue(page.session_state["history"])
