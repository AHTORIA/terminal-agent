"""Independent Streamlit clients, synthetic verified login claims, real graph and SQLite.

The scripted LLM exercises control paths. These tests never call a provider.
"""
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

import app
from account_memory import profile, store
from account_memory.identity import AccessError, authorize
from test_account_store import CLIENT, ISSUER, TEST_VECTOR, claims, install


@unittest.skipUnless(find_spec("cryptography"), "account encryption dependency")
class AccountPageTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "account.db"
        install(self.db)
        self.user = claims()
        self.config = dict(enabled=True, backend="sqlite", database_path=str(self.db),
                           issuer=ISSUER, encryption_key=TEST_VECTOR)
        self.calls = []
        self.answers = dict(
            ResponsePlan=dict(intent="交流", tone="平静", steps=["回应"]),
            MemoryProposal=dict(facts=[], lookup_terms=[]),
            draft=AIMessage(content="收到"),
            DraftAssessment=dict(base_score=90, Fact_Accuracy=10, max_characters=None,
                                 comments="通过", fact_claims=[]),
        )
        self.hook = None
        model = Mock()
        model.with_structured_output.side_effect = lambda schema: Mock(
            invoke=lambda messages: self.answer(schema.__name__, messages))
        model.invoke.side_effect = lambda messages: self.answer("draft", messages)
        app.st.cache_resource.clear()
        self.addCleanup(app.st.cache_resource.clear)
        for change in (patch.object(app.st, "user", self.user),
                       patch.object(app.model_api, "configured_model", return_value=model)):
            change.start()
            self.addCleanup(change.stop)

    def answer(self, name, messages):
        data = json.loads(messages[-1].content)
        self.calls.append((name, data))
        if self.hook:
            self.hook(name)
        return self.answers[name]

    def server(self):
        return store.Store(authorize(self.user, ISSUER, CLIENT), store.SQLite(str(self.db)), TEST_VECTOR)

    def record(self):
        return profile.Record.model_validate_json(self.server().load().data)

    def valid(self, p):
        self.assertFalse(p.exception, [e.value for e in p.exception])
        if "storage" in p.session_state:
            self.addCleanup(p.session_state["storage"].cleanup)
        return p

    def fresh(self, **params):
        p = AppTest.from_file(str(Path(app.__file__)), default_timeout=20)
        p.secrets.update(auth=dict(client_id=CLIENT), account_memory=dict(self.config, **params))
        return self.valid(p.run())

    def click(self, p, key):
        return self.valid(p.button(key=key).click().run())

    def toggle(self, p, key):
        return self.valid(p.checkbox(key=key).check().run())

    def send(self, p, text):
        self.calls.clear()
        return self.valid(p.chat_input[0].set_value(text).run())

    def enable(self):
        return self.click(self.fresh(), "account_enable")

    def set_name(self, p, text):
        self.toggle(p, "manage_memory")
        self.valid(p.text_input(key="preferred_name_input").set_value(text).run())
        self.click(p, "apply_name")

    def save_fact(self, p):
        self.answers["MemoryProposal"] = dict(facts=[dict(key="hobby", value="日晷")], lookup_terms=[])
        self.send(p, "我喜欢日晷。")
        self.answers["MemoryProposal"] = dict(facts=[], lookup_terms=["hobby"])

    def test_opt_in_rebinds_empty_space_and_same_account_new_client_restores(self):
        p = self.fresh()
        self.send(p, "访客消息")
        self.assertIsNone(self.server().load())
        guest = p.session_state["visitor"]
        self.click(p, "account_enable")
        self.assertFalse(p.session_state["history"])
        self.assertNotEqual(p.session_state["visitor"], guest)
        self.set_name(p, "北杉")
        self.save_fact(p)
        self.assertFalse(p.session_state["failure"])
        q = self.fresh()
        self.assertNotEqual(p.session_state["visitor"], q.session_state["visitor"])
        self.assertEqual([m.content for m in q.session_state["history"]], ["我喜欢日晷。", "收到"])
        day = self.record().recent[0].day
        self.assertEqual(sum(f"续聊片段 · {day}" in box.value for box in q.markdown), 2)
        self.toggle(q, "manage_memory")
        self.assertEqual(q.session_state["name_seen"].value, "北杉")
        self.send(q, "想接着聊。")
        self.assertIn("日晷", str(self.calls))
        self.assertNotIn("访客消息", str(self.calls))
        self.assertNotIn(self.user["sub"], str(self.calls))

    def test_same_name_other_account_switch_cannot_inherit_retry_or_form(self):
        p = self.enable()
        self.set_name(p, "南风")
        self.save_fact(p)
        old = p.session_state["storage"].name
        self.user.update(sub="fixture-b", email="same@example.invalid")
        p.query_params["sub"] = "fixture-a"
        self.send(p, "不能重放")
        self.assertFalse(self.calls)
        self.assertFalse(Path(old).exists())
        self.assertFalse(p.session_state["history"])
        self.assertNotIn("resume_record", p.session_state)
        self.assertIsNone(self.server().load())
        self.click(p, "account_enable")
        self.assertFalse(self.record().facts)
        self.send(p, "继续。")
        self.assertNotIn("日晷", str(self.calls))
        self.assertNotIn("南风", str(self.calls))
        self.user.update(sub="fixture-a")
        self.assertIn("南风", str(self.record()))

    def test_correct_remove_and_late_submit(self):
        p = self.enable()
        self.save_fact(p)
        old = self.fresh()
        self.toggle(p, "fact_view")
        self.valid(p.text_input(key="fact_replacement_0").set_value("风车").run())
        self.click(p, "fact_edit")
        self.assertIn("日晷", str(self.record()))
        self.click(p, "fact_commit")
        self.assertFalse(self.record().recent)
        self.assertEqual([f.value for f in self.record().facts if f.confirmed], ["风车"])
        self.send(old, "继续")
        self.assertFalse(self.calls)
        self.assertFalse(old.chat_input)
        self.assertNotIn("history", old.session_state)
        self.assertTrue(old.warning)
        self.click(old, "account_reload")
        self.send(old, "聊聊兴趣。")
        self.assertIn("风车", str(self.calls))
        self.assertNotIn("日晷", str(self.calls))
        q = self.fresh()
        self.toggle(q, "fact_view")
        self.click(q, "fact_remove")
        self.click(q, "fact_commit")
        self.assertFalse(self.record().facts)
        self.assertFalse(self.record().recent)
        self.send(self.fresh(), "你在吗？")
        self.assertNotIn("风车", str(self.calls))
        self.assertNotIn("日晷", str(self.calls))

    def test_confirm_clear_recreate_and_abandon_stale_form(self):
        p = self.enable()
        self.set_name(p, "云汀")
        old = self.fresh()
        self.toggle(old, "manage_memory")
        self.valid(old.text_input(key="preferred_name_input").set_value("旧页").run())
        self.assertTrue(p.button(key="account_erase").disabled)
        self.toggle(p, "account_erase_yes")
        self.click(p, "account_erase")
        self.assertIsNone(self.server().load())
        self.click(p, "account_enable")
        self.click(old, "apply_name")
        self.assertFalse(old.success)
        self.assertFalse(old.chat_input)
        self.assertFalse(self.record().facts)
        self.assertFalse(self.calls)

    def test_failed_review_or_timeout_never_leaks_into_future_save(self):
        for fault in ("critic", "network"):
            with self.subTest(fault=fault):
                p = self.fresh()
                if "resume_record" not in p.session_state:
                    self.click(p, "account_enable")
                before = self.server().load()
                def interrupt(name):
                    if fault == "network" and name == "draft":
                        raise TimeoutError("private-text")
                self.hook = interrupt
                self.answers["DraftAssessment"]["base_score"] = 20
                self.save_fact(p)
                self.assertTrue(p.session_state["failure"])
                self.assertFalse(any("正在准备回复" in c.value for c in p.caption))
                self.assertNotIn("private-text", str(p.warning))
                self.assertEqual(before, self.server().load())
                self.assertFalse(self.fresh().session_state["pending"])
                self.hook = None
                self.answers["DraftAssessment"]["base_score"] = 90
                self.send(p, "这次只想随便聊。")
                self.assertNotIn("日晷", str(self.calls))
                self.assertNotIn("日晷", str(self.record()))

    def test_offline_commit_does_not_claim_success_or_replay(self):
        p = self.enable()
        self.toggle(p, "manage_memory")
        self.valid(p.text_input(key="preferred_name_input").set_value("时雨").run())
        with patch.object(store.Store, "save", side_effect=AccessError):
            self.click(p, "apply_name")
        self.assertFalse(p.success)
        self.assertFalse(p.chat_input)
        self.assertTrue(p.warning)
        self.assertNotIn("resume_record", p.session_state)
        self.assertFalse(self.record().facts)
        self.click(p, "account_reload")
        self.assertFalse(p.success)
        self.assertFalse(self.record().facts)
        self.assertFalse(self.calls)

    def test_remote_erasure_during_generation_blocks_publication_and_writeback(self):
        p = self.enable()
        self.set_name(p, "花屿")
        server = self.server()
        version = server.load().revision
        self.hook = lambda method: server.erase(version) if method == "draft" else None
        self.save_fact(p)
        self.assertTrue(any(k == "draft" for k, _ in self.calls))
        self.assertIsNone(server.load())
        self.assertFalse(p.chat_input)
        self.assertFalse(p.success)
        self.assertNotIn("pending", p.session_state)
        self.assertFalse(any("日晷" in box.value or "收到" in box.value for box in p.markdown))

    def test_no_account_without_explicit_opt_in_and_verified_identity(self):
        p = self.fresh(enabled=False)
        self.assertNotIn("account_enable", [b.key for b in p.button])
        self.user.update(is_logged_in=False)
        p = self.fresh()
        self.assertIn("account_login", [b.key for b in p.button])
        p.query_params["user_id"] = self.user["sub"]
        self.valid(p.run())
        self.assertNotIn("account_enable", [b.key for b in p.button])
        self.user.update(is_logged_in=True, exp=1)
        p = self.fresh()
        self.assertFalse(p.chat_input)
        self.assertNotIn("storage", p.session_state)
        self.assertFalse(self.calls)

    def test_temporary_independent_and_reference_chat_do_not_sync(self):
        p = self.enable()
        self.set_name(p, "岸青")
        self.save_fact(p)
        before = self.server().load()
        self.send(p, "请不要保存，今天想看彩虹。")
        self.assertNotIn("日晷", str(self.calls))
        self.assertNotIn("岸青", str(self.calls))
        self.assertEqual(self.server().load(), before)
        p.text_area[0].input("小白：周五有活动。")
        next(b for b in p.button if b.label == "导入到当前对话").click().run()
        self.send(p, "小白说了什么？")
        self.assertEqual(self.server().load(), before)
        self.assertNotIn("日晷", str(self.calls))
        self.assertNotIn("小白", str(self.record()))
        self.toggle(p, "current_only")
        self.send(p, "这次想聊的颜色是橘红。")
        self.assertNotIn("日晷", str(self.calls))
        self.assertTrue(self.record().single)
        self.assertFalse(self.record().recent)
        self.assertNotIn("橘红", str(self.record()))
        q = self.fresh()
        self.assertTrue(q.checkbox(key="current_only").value)
        self.click(q, "pause_sending")
        r = self.fresh()
        self.assertTrue(r.chat_input[0].disabled)
        self.click(r, "resume_sending")
        self.assertFalse(self.record().paused)
        self.assertTrue(self.record().single)

    def test_paused_account_can_remove_name_without_sending(self):
        p = self.enable()
        self.set_name(p, "小舟")
        self.click(p, "pause_sending")
        q = self.fresh()
        self.toggle(q, "manage_memory")
        self.toggle(q, "confirm_name_remove")
        self.click(q, "remove_name")
        self.assertTrue(self.record().paused)
        self.assertFalse(self.record().facts)
        self.assertFalse(self.calls)

    def test_overdue_pending_login_and_overdue_names_do_not_send(self):
        p = self.enable()
        self.set_name(p, "小舟")
        self.send(p, "请别叫我小舟了。")
        self.assertFalse(self.calls)
        self.assertTrue(self.record().waiting)
        q = self.fresh()
        self.assertTrue(q.chat_input[0].disabled)
        self.click(q, "keep_address")
        self.assertFalse(self.record().waiting)
        self.user.update(exp=0)
        self.send(q, "刚过期")
        self.assertFalse(self.calls)
        self.assertFalse(q.chat_input)
        self.assertNotIn("history", q.session_state)

    def test_locked_screen_allows_logout_even_after_expiration(self):
        self.user.update(exp=1)
        p = self.fresh()
        with patch.object(app.st, "logout") as logout:
            self.click(p, "account_sign_out")
        logout.assert_called_once()
        self.assertFalse(self.calls)

    def test_server_logout_revokes_other_open_tabs_of_same_login(self):
        p = self.enable()
        self.set_name(p, "青木")
        other = self.fresh()
        with patch.object(app.st, "logout") as logout:
            self.click(p, "account_logout")
        logout.assert_called_once()
        self.send(other, "继续聊天。")
        self.assertFalse(self.calls)
        self.assertNotIn("history", other.session_state)
        self.assertFalse(other.chat_input)
        self.user.update(nonce="fresh-login")
        self.assertIn("青木", str(self.record()))

    def test_expiry_on_live_page_and_confirmed_retention(self):
        from datetime import date, timedelta
        start = date(2025, 12, 24)
        with patch.object(profile, "today", return_value=start):
            p = self.enable()
            self.set_name(p, "兰舟")
            self.save_fact(p)
        with patch.object(profile, "today", return_value=start + timedelta(days=14)):
            self.send(p, "已经过去两周。")
            self.assertFalse(self.calls)
            self.assertFalse(p.chat_input)
            q = self.fresh()
            self.assertFalse(q.session_state["history"])
            self.assertIn("兰舟", str(self.record()))
            self.assertNotIn("日晷", str(self.record()))
            self.save_fact(q)
            self.toggle(q, "fact_view")
            self.click(q, "retain_selected_fact")
            self.assertTrue(all(f.confirmed for f in self.record().facts))
        with patch.object(profile, "today", return_value=start + timedelta(days=67)):
            q = self.fresh()
            self.assertFalse(q.session_state["history"])
            self.assertIn("日晷", str(self.record()))
            self.assertIn("兰舟", str(self.record()))
            saved = self.server().load()
            self.answers["MemoryProposal"] = dict(facts=[dict(key="hobby", value="拼图")], lookup_terms=[])
            self.send(q, "我喜欢拼图。")
            # A new interest might coexist with the confirmed one. Keep the
            # entire committed record until the user explicitly changes it.
            self.assertEqual(self.server().load(), saved)
            self.assertTrue(any("手动修改" in w.value for w in q.warning))
            self.assertNotIn("拼图", str(self.record()))
            self.assertFalse(self.record().recent)
            self.toggle(q, "fact_view")
            self.valid(q.text_input(key="fact_replacement_0").set_value("拼图").run())
            self.click(q, "fact_edit")
            self.click(q, "fact_commit")
            self.assertEqual([(f.value, f.confirmed) for f in self.record().facts if f.key == "hobby"],
                             [("拼图", True)])
            self.assertNotIn("日晷", str(self.record()))

    def test_fake_storage_corruption_never_defaults_to_empty_success(self):
        self.server().save(None, b'{"format":"future"}')
        before = self.server().load()
        p = self.fresh()
        self.assertFalse(p.chat_input)
        self.assertFalse(p.success)
        self.assertTrue(p.warning)
        self.assertEqual(before, self.server().load())
        self.assertFalse(self.calls)

    def test_approved_chat_can_only_publish_after_successful_server_commit(self):
        p = self.enable()
        before = self.server().load()
        with patch.object(store.Store, "save", side_effect=AccessError):
            self.save_fact(p)
        self.assertTrue(p.warning)
        self.assertFalse(p.chat_input)
        self.assertNotIn("history", p.session_state)
        self.assertFalse(any("收到" in box.value or "日晷" in box.value for box in p.markdown))
        self.assertEqual(before, self.server().load())

    def test_local_player_cannot_become_part_of_synced_recent_messages(self):
        p = self.enable()
        old = self.server().load()
        self.click(p, "topic_1")
        self.assertTrue(p.session_state["history"])
        self.assertFalse(self.calls)
        self.assertEqual(old, self.server().load())
        self.assertFalse(self.fresh().session_state["history"])

    def test_expiration_drops_a_paraphrase_but_not_unrelated_new_conversation(self):
        from datetime import date, timedelta
        start = date(2026, 2, 12)
        with patch.object(profile, "today", return_value=start):
            p = self.enable()
            self.save_fact(p)
        with patch.object(profile, "today", return_value=start + timedelta(days=13)):
            q = self.fresh()
            self.answers["draft"] = AIMessage(content="想聊那个靠太阳报时的东西吗？")
            self.send(q, "聊聊我的兴趣吧。")
            self.assertIn("日晷", str(self.calls))
            self.answers["MemoryProposal"] = dict(facts=[], lookup_terms=[])
            self.answers["draft"] = AIMessage(content="我在听。")
            self.send(q, "今天我换了一个新发型。")
        with patch.object(profile, "today", return_value=start + timedelta(days=14)):
            r = self.fresh()
            self.assertEqual([m.content for m in r.session_state["history"]], ["今天我换了一个新发型。", "我在听。"])
            self.assertNotIn("日晷", str(self.record()))
            self.assertNotIn("太阳", str(self.record()))

    def limited(self):
        p = self.fresh()
        self.toggle(p, "account_confirmed_only")
        self.click(p, "account_enable")
        self.assertTrue(self.record().confirmed_only)
        return p

    def test_private_scope_never_transfers_unconfirmed_records_or_tail(self):
        p = self.limited()
        self.set_name(p, "微澜")
        initial = self.server().load()
        self.save_fact(p)
        self.assertEqual(self.server().load(), initial)
        self.assertFalse(self.fresh().session_state["history"])
        self.toggle(p, "fact_view")
        self.assertEqual([f.value for f in p.session_state["fact_rows"]], ["日晷"])
        self.click(p, "retain_selected_fact")
        self.assertEqual({f.value for f in self.record().facts}, {"微澜", "日晷"})
        self.assertFalse(self.record().recent)
        q = self.fresh()
        self.send(q, "我们继续聊。")
        self.assertIn("日晷", str(self.calls))
        self.assertFalse(self.record().recent)
        saved = self.server().load()
        self.answers["MemoryProposal"] = dict(facts=[dict(key="hobby", value="陶艺")], lookup_terms=[])
        self.send(q, "我喜欢陶艺。")
        self.assertEqual(self.server().load(), saved)
        self.assertTrue(any("手动修改" in w.value for w in q.warning))
        self.assertIsNone(q.session_state["pending"])
        self.toggle(q, "fact_view")
        self.assertEqual([f.value for f in q.session_state["fact_rows"]], ["日晷"])

    def test_switch_to_limited_clears_recent_switch_back_never_backfills(self):
        p = self.enable()
        self.set_name(p, "荷香")
        self.save_fact(p)
        self.toggle(p, "account_scope_change")
        self.assertTrue(self.record().recent)
        self.click(p, "account_scope_apply")
        self.assertTrue(self.record().confirmed_only)
        self.assertEqual([f.value for f in self.record().facts], ["荷香"])
        self.assertFalse(self.record().recent)
        self.save_fact(p)
        self.toggle(p, "account_scope_change")
        self.click(p, "account_scope_apply")
        self.assertFalse(self.record().confirmed_only)
        self.assertFalse(self.record().recent)
        self.assertFalse(p.session_state["history"])
        self.send(p, "这次想聊什么？")
        self.assertNotIn("日晷", str(self.calls))
        self.assertNotIn("日晷", str(self.record()))

    def test_confirmed_fact_survives_a_conflicting_model_guess_in_full_mode(self):
        p = self.enable()
        self.save_fact(p)
        self.toggle(p, "fact_view")
        self.click(p, "retain_selected_fact")
        saved = self.server().load()
        self.assertTrue(self.record().facts[0].confirmed)
        q = self.fresh()
        self.answers["MemoryProposal"] = dict(facts=[dict(key="hobby", value="茶艺")], lookup_terms=[])
        # The quote is real but describes a friend, not the owner of the profile.
        self.send(q, "朋友喜欢茶艺。")
        self.assertEqual([f.value for f in self.record().facts], ["日晷"])
        self.assertEqual(self.server().load(), saved)
        self.assertTrue(any("手动修改" in box.value for box in q.warning))
        self.assertIsNone(q.session_state["pending"])
        self.toggle(q, "fact_view")
        self.assertEqual([row.value for row in q.session_state["fact_rows"]], ["日晷"])
        self.answers["MemoryProposal"] = dict(facts=[], lookup_terms=["hobby"])
        self.send(q, "我们接着聊。")
        self.assertNotIn("茶艺", str(self.record()))
        self.assertNotIn("茶艺", str(self.calls))
        self.send(self.fresh(), "还是聊聊原来的话题。")
        self.assertNotIn("茶艺", str(self.calls))
        self.assertIn("日晷", str(self.calls))

    def test_limited_or_temporary_cannot_publish_a_fictitious_persistent_save(self):
        p = self.limited()
        before = self.server().load()
        self.answers["draft"] = AIMessage(content="我已经帮你保存了。")
        self.save_fact(p)
        self.assertTrue(p.session_state["failure"])
        self.assertEqual(self.server().load(), before)
        self.assertFalse(any("帮你保存" in box.value for box in p.markdown))
        self.send(p, "这条不要保存。我喜欢日晷。")
        self.assertEqual(self.server().load(), before)
        self.assertFalse(any("帮你保存" in box.value for box in p.markdown))
        self.assertIsNone(p.session_state["pending"])

    def test_do_not_misremember_is_not_a_storage_veto(self):
        p = self.enable()
        self.save_fact(p)
        self.answers["MemoryProposal"] = dict(facts=[dict(key="hobby", value="剪纸")], lookup_terms=[])
        self.send(p, "更正一下，我喜欢剪纸。请不要记错。")
        self.assertEqual([f.value for f in self.record().facts], ["剪纸"])
        self.assertFalse(self.record().recent)
        saved = self.server().load()
        self.answers["MemoryProposal"] = dict(facts=[dict(key="hobby", value="速写")], lookup_terms=[])
        self.send(p, "别记住这条，我喜欢速写。")
        self.assertEqual(self.server().load(), saved)

    def test_unusable_model_fact_rolls_back_without_locking_or_publishing(self):
        p = self.enable()
        self.set_name(p, "浅白")
        before = self.server().load()
        self.answers["MemoryProposal"] = dict(facts=[dict(key="role", value="舰长")], lookup_terms=[])
        self.send(p, "今晚玩游戏选了舰长。")
        self.assertEqual(self.server().load(), before)
        self.assertTrue(p.chat_input)
        self.assertIsNone(p.session_state["pending"])
        self.assertTrue(any("未保存" in box.value for box in p.warning))
        self.assertFalse(any("收到" in box.value for box in p.markdown))
        self.answers["MemoryProposal"] = dict(facts=[], lookup_terms=["role", "preferred_name"])
        self.send(p, "聊聊这个周末。")
        self.assertNotIn("舰长", str(self.calls))
        self.assertNotIn("舰长", str(self.record()))
        self.assertIn("浅白", str(self.calls))
        self.assertFalse(p.session_state["failure"])

    def test_ambiguous_name_objection_remains_pending_on_another_device(self):
        p = self.enable()
        self.set_name(p, "夜航")
        self.send(p, "别叫我夜航了。")
        self.assertFalse(self.calls)
        self.assertTrue(self.record().waiting)
        p = self.fresh()
        self.assertTrue(p.chat_input[0].disabled)
        self.assertTrue(p.button(key="keep_address"))
        self.toggle(p, "manage_memory")
        self.toggle(p, "confirm_name_remove")
        self.click(p, "remove_name")
        self.assertFalse(self.record().waiting)
        self.assertFalse(self.record().facts)
        q = self.fresh()
        self.assertFalse(q.chat_input[0].disabled)
        self.send(q, "继续聊。")
        self.assertNotIn("夜航", str(self.calls))

    def test_user_can_add_edit_remove_and_isolate_a_missed_preference(self):
        p = self.limited()
        self.toggle(p, "fact_view")
        prior = self.server().load()
        value = "等车时请陪我聊园艺，先别问进度。"
        self.valid(p.text_input(key="account_support_text").set_value(value).run())
        self.assertEqual(self.server().load(), prior)
        self.click(p, "account_support_save")
        self.assertFalse(self.calls)
        self.assertEqual([(f.value, f.confirmed) for f in self.record().facts], [(value, True)])
        self.assertFalse(self.record().recent)
        q = self.fresh()
        self.send(q, "我还在等车。")
        self.assertIn(value, str(self.calls))
        self.send(q, "这条不要保存。我还在等车。")
        self.assertNotIn(value, str(self.calls))
        self.toggle(q, "fact_view")
        self.assertNotIn("account_support_text", [box.key for box in q.text_input])
        replace = "等车时可以聊聊风景。"
        self.valid(q.text_input(key="fact_replacement_0").set_value(replace).run())
        self.click(q, "fact_edit")
        self.click(q, "fact_commit")
        self.assertNotIn(value, str(self.record()))
        self.user.update(sub="fixture-b")
        self.send(self.fresh(), "我还在等车。")
        self.assertNotIn("风景", str(self.calls))
        self.user.update(sub="fixture-a")
        r = self.fresh()
        self.send(r, "你好。")
        self.assertIn(replace, str(self.calls))
        self.assertNotIn(value, str(self.calls))
        self.toggle(r, "fact_view")
        self.click(r, "fact_remove")
        self.click(r, "fact_commit")
        self.send(self.fresh(), "等车中。")
        self.assertNotIn(replace, str(self.calls))
        self.assertFalse(self.record().facts)

    def test_no_model_can_create_the_user_note_and_no_stale_form_can_submit_it(self):
        p = self.enable()
        self.answers["MemoryProposal"] = dict(facts=[dict(key="manual_support", value="打鼓")], lookup_terms=[])
        self.send(p, "我喜欢打鼓。")
        self.assertFalse(self.record().facts)
        self.toggle(p, "fact_view")
        self.valid(p.text_input(key="account_support_text").set_value("过期页面的偏好").run())
        self.set_name(self.fresh(), "春草")
        self.click(p, "account_support_save")
        self.assertFalse(p.chat_input)
        self.assertNotIn("过期页面", str(self.record()))
        self.assertFalse(p.success)
