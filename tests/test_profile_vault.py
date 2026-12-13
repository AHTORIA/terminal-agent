"""Synthetic-only at-rest, crash, migration and revision checks for Echo profiles."""
from __future__ import annotations

import hashlib
import pickle
import secrets
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from datetime import date
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from profile_vault import TransientDatabase, VaultError
from web_profiles import contains_code, create_profile, restore_profile

ROOT = Path(__file__).resolve().parents[1]
CORE = "examples.emotional-companion.core."
management = import_module(CORE + "management")
memory = import_module(CORE + "memory")
schema = import_module(CORE + "schema")
QUOTE = "我喜欢拼装海港模型"
NEXT = "我喜欢雕刻软木"


def turn(path, uid, turn_id, text=QUOTE, *, key="hobby", today=date(2026, 2, 10)):
    state = schema.AgentState(user_id=uid, turn_id=turn_id, user_input=text,
                              plan=schema.ResponsePlan(intent="倾听", tone="温和", steps=["倾听"]))
    proposal = dict(facts=[{"key": key, "value": text}], lookup_terms=[])
    model = SimpleNamespace(with_structured_output=lambda cls: SimpleNamespace(invoke=lambda messages: proposal))
    memory.process_memory_turn(state, model, path, today)


class VaultTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "用户及模型"
        self.profile, self.code = create_profile(self.root)
        self.handle = self.profile.database
        self.uid = self.profile.user_id

    def legacy(self):
        code = "echo1_" + secrets.token_urlsafe(32)
        digest = lambda purpose: hashlib.sha256(f"{purpose}/{code}".encode("ascii")).hexdigest()
        path = self.root / (digest("db") + ".sqlite3")
        return path, code, digest("user")

    def test_encrypted_database_and_rollback_journal(self):
        turn(self.handle, self.uid, "one")
        self.assertTrue(contains_code(self.code))
        self.assertNotIn(self.code, str(self.profile))
        self.assertNotIn(self.code, repr(self.handle))
        with self.assertRaises(TypeError):
            pickle.dumps(self.profile)
        with self.assertRaises(TypeError):
            Path(self.handle)  # No implicit coercion to an unkeyed filename.
        with closing(self.handle.connect()) as db:
            self.assertEqual(int(db.execute("PRAGMA cipher_status").fetchone()[0]), 1)
            self.assertEqual(int(db.execute("PRAGMA cipher_use_hmac").fetchone()[0]), 1)
            self.assertEqual(int(db.execute("PRAGMA temp_store").fetchone()[0]), 2)
            self.assertEqual(db.execute("PRAGMA cipher_integrity_check").fetchall(), [])
            db.execute("BEGIN IMMEDIATE")
            db.execute("UPDATE memory_facts SET value=?", (NEXT,))
            self.assertTrue(Path(str(self.handle.path) + "-journal").is_file())
            for file in self.root.iterdir():
                for marker in (self.code, self.uid, QUOTE, NEXT, "memory_facts"):
                    self.assertNotIn(marker.encode(), file.read_bytes())
            db.rollback()
        with closing(sqlite3.connect(self.handle.path)) as db:
            with self.assertRaises(sqlite3.DatabaseError):
                db.execute("SELECT count(*) FROM sqlite_master").fetchone()
        self.assertEqual(management.list_memories(self.handle, self.uid)[0]["value"], QUOTE)

    def test_missing_driver_or_unkeyed_driver_never_falls_back(self):
        turn(self.handle, self.uid, "one")
        before = self.handle.read_bytes()
        with patch("profile_vault.cipher", None):
            with self.assertRaises(VaultError):
                self.handle.connect()
            with self.assertRaises(VaultError):
                create_profile(self.root)
        with patch("profile_vault.cipher", sqlite3):
            with self.assertRaises(VaultError):
                create_profile(self.root)
        self.assertEqual(before, self.handle.read_bytes())
        self.assertEqual(list(self.root.glob("*.sqlite3")), [self.handle.path])

    def test_damaged_swapped_or_missing_database_is_rejected_without_recreation(self):
        other, code = create_profile(self.root)
        turn(self.handle, self.uid, "one")
        other.database.path.write_bytes(self.handle.read_bytes())
        self.assertIsNone(restore_profile(self.root, code))
        damaged = bytearray(self.handle.read_bytes())
        damaged[-32] ^= 1  # Damage a non-header page, not just the first page.
        self.handle.path.write_bytes(damaged)
        self.assertIsNone(restore_profile(self.root, self.code))
        self.assertEqual(self.handle.read_bytes(), damaged)
        self.handle.path.unlink()
        with self.assertRaises(VaultError):
            self.handle.connect()
        self.assertFalse(self.handle.path.exists())

    def test_legacy_copy_is_explicit_read_only_and_idempotent(self):
        path, code, uid = self.legacy()
        self.assertTrue(contains_code(code))
        turn(path, uid, "old")
        management.set_care_enabled(path, uid, False)
        snapshot = path.read_bytes()
        self.assertIn(QUOTE.encode(), snapshot)
        self.assertIsNone(restore_profile(self.root, code))
        with patch("profile_vault.os.link", side_effect=OSError("synthetic interrupted publication")):
            self.assertIsNone(restore_profile(self.root, code, migrate_plaintext=True))
        self.assertEqual(path.read_bytes(), snapshot)
        self.assertFalse(list(self.root.glob(".vault-*")))
        profile = restore_profile(self.root, code, migrate_plaintext=True)
        self.assertTrue(profile.plaintext_remains)
        self.assertEqual(profile.user_id, uid)
        self.assertEqual(management.list_memories(profile.database, uid), management.list_memories(path, uid))
        self.assertFalse(management.care_enabled(profile.database, uid))
        self.assertNotIn(QUOTE.encode(), profile.database.read_bytes())
        management.forget(profile.database, uid)
        again = restore_profile(self.root, code, migrate_plaintext=True)
        self.assertEqual(management.list_memories(again.database, uid), [])
        self.assertEqual(path.read_bytes(), snapshot)
        profile.database.path.write_bytes(b"broken")
        self.assertIsNone(restore_profile(self.root, code, migrate_plaintext=True))
        self.assertEqual(profile.database.read_bytes(), b"broken")
        self.assertEqual(path.read_bytes(), snapshot)

    def test_legacy_wrong_owner_or_active_journal_refused(self):
        path, code, uid = self.legacy()
        turn(path, "another-person", "other")
        self.assertIsNone(restore_profile(self.root, code, migrate_plaintext=True))
        path, code, uid = self.legacy()
        turn(path, uid, "plain")
        Path(str(path) + "-journal").touch()
        self.assertIsNone(restore_profile(self.root, code, migrate_plaintext=True))
        path, code, uid = self.legacy()
        path.touch()
        migrated = restore_profile(self.root, code, migrate_plaintext=True)
        self.assertTrue(migrated.plaintext_remains)
        self.assertEqual(management.list_memories(migrated.database, uid), [])

    def test_cold_wal_legacy_is_rejected_before_any_plaintext_sidecars(self):
        path, code, uid = self.legacy()
        turn(path, uid, "one")
        with closing(sqlite3.connect(path)) as db:
            self.assertEqual(db.execute("PRAGMA journal_mode=WAL").fetchone(), ("wal",))
        self.assertEqual(list(self.root.glob(path.name + "*")), [path])
        before = path.read_bytes()
        self.assertIsNone(restore_profile(self.root, code, migrate_plaintext=True))
        self.assertEqual(list(self.root.glob(path.name + "*")), [path])
        self.assertEqual(path.read_bytes(), before)

    def test_migration_rejects_incompatible_but_physically_intact_old_profile(self):
        for mismatch in ("missing_columns", "projection", "unknown_version", "unknown_control"):
            with self.subTest(mismatch=mismatch):
                path, code, uid = self.legacy()
                if mismatch != "missing_columns":
                    turn(path, uid, "one")
                with closing(sqlite3.connect(path)) as db, db:
                    if mismatch == "missing_columns":
                        db.execute("CREATE TABLE memory_events(user_id TEXT,key TEXT,value TEXT)")
                        db.execute("INSERT INTO memory_events VALUES(?,?,?)", (uid, "hobby", QUOTE))
                    elif mismatch == "projection":
                        db.execute("UPDATE memory_facts SET value=?", (NEXT,))
                    elif mismatch == "unknown_version":
                        db.execute("UPDATE memory_schema SET version=999")
                    else:
                        db.execute("INSERT INTO companion_controls VALUES(?,?,?)", (uid, "v", 2))
                    self.assertEqual(db.execute("PRAGMA integrity_check").fetchall(), [("ok",)])
                before = path.read_bytes()
                files = set(self.root.glob("*.sqlite3"))
                self.assertIsNone(restore_profile(self.root, code, migrate_plaintext=True))
                self.assertEqual(path.read_bytes(), before)
                self.assertEqual(set(self.root.glob("*.sqlite3")), files)

    def test_migration_preserves_revisions_titles_retirements_and_timestamps(self):
        path, code, uid = self.legacy()
        turn(path, uid, "first", "《云门》的会场是月桂厅", key="venue")
        turn(path, uid, "second", "《云门》的会场是紫藤厅", key="venue", today=date(2026, 3, 1))
        turn(path, uid, "third", "《海浪》的会场是月桂厅", key="venue")
        turn(path, uid, "retire")
        management.forget(path, uid, "retire")
        management.set_care_enabled(path, uid, False)
        before = path.read_bytes()
        profile = restore_profile(self.root, code, migrate_plaintext=True)
        self.assertTrue(profile)
        self.assertEqual(management.get_revision(path, uid), management.get_revision(profile.database, uid))
        self.assertEqual(management.list_memories(path, uid), management.list_memories(profile.database, uid))
        with self.assertRaises(schema.DataConflict):
            turn(profile.database, uid, "retire")
        management.correct_memory(profile.database, uid, "first", "《云门》的会场是星海厅")
        with closing(profile.database.connect()) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM memory_title_facts").fetchone(), (2,))
            self.assertEqual(db.execute("SELECT status,event_on FROM memory_events WHERE value=?",
                                        ("《云门》的会场是星海厅",)).fetchone(), ("history", "2026-02-10"))
        self.assertEqual(path.read_bytes(), before)

    def test_recent_and_historical_edits_refresh_slots_and_clear_dependencies(self):
        turn(self.handle, self.uid, "first")
        turn(self.handle, self.uid, "second", NEXT, today=date(2026, 4, 16))
        edited = management.correct_memory(self.handle, self.uid, "first", "我喜欢搭建冰屋",
                                           today=date(2026, 6, 15))
        rows = management.list_memories(self.handle, self.uid)
        historical = next(row for row in rows if row["source_turn_id"] == edited)
        self.assertTrue(edited.startswith("edit_"))
        self.assertEqual(historical["status"], "history")
        self.assertEqual(historical["recorded_on"], "2026-06-15")
        self.assertEqual(historical["event_on"], "2026-02-10")
        with closing(self.handle.connect()) as db:
            self.assertEqual(db.execute("SELECT value FROM memory_facts").fetchall(), [(NEXT,)])
            self.assertFalse(db.execute("SELECT * FROM memory_topics WHERE token='海港'").fetchall())
            self.assertTrue(db.execute("SELECT * FROM memory_topics WHERE token='冰屋'").fetchall())
            self.assertFalse(db.execute("SELECT * FROM memory_turns").fetchall())
        revision = management.get_revision(self.handle, self.uid)
        new = management.correct_memory(self.handle, self.uid, "second", "我喜欢拉花")
        self.assertNotEqual(revision, management.get_revision(self.handle, self.uid))
        with closing(self.handle.connect()) as db:
            self.assertEqual(db.execute("SELECT value,source_turn_id FROM memory_facts").fetchall(),
                             [("我喜欢拉花", new)])
        with self.assertRaises(schema.DataConflict):
            turn(self.handle, self.uid, "first")
        self.assertEqual(management.forget(self.handle, self.uid, new), 1)
        self.assertEqual([r["status"] for r in management.list_memories(self.handle, self.uid)], ["history"])

    def test_edit_rejects_stale_mixed_private_or_different_owners_and_rolls_back(self):
        original = "《山鸟》的展览场地是星园"
        turn(self.handle, self.uid, "one", original, key="venue")
        rows = management.list_memories(self.handle, self.uid)
        for uid, source, quote in (
            (self.uid, "lost", original),
            ("someone-else", "one", "《山鸟》的展览场地是梨园"),
            (self.uid, "one", "《夜行》的展览场地是梨园"),
            (self.uid, "one", "《山鸟》的展览场地是梨园，但请别记住"),
            (self.uid, "one", f"《山鸟》的展览场地是{self.code}"),
            (self.uid, "one", "《山鸟》的展览场地是哪儿？"),
        ):
            with self.assertRaises(ValueError):
                management.correct_memory(self.handle, uid, source, quote)
        with patch.object(memory, "_save_fact", side_effect=sqlite3.DatabaseError("synthetic write failure")):
            with self.assertRaises(sqlite3.DatabaseError):
                management.correct_memory(self.handle, self.uid, "one", "《山鸟》的展览场地是梨园")
        self.assertEqual(management.list_memories(self.handle, self.uid), rows)
        with closing(self.handle.connect()) as db, db:
            db.execute("INSERT INTO companion_tools VALUES(?,?,?,?)", (self.uid, "one", "tool", "{}"))
        with self.assertRaises(ValueError):
            management.correct_memory(self.handle, self.uid, "one", "《山鸟》的展览场地是梨园")

    def test_distinct_ram_databases_and_no_persistent_session_content(self):
        with closing(TransientDatabase(self.root)) as a, closing(TransientDatabase(self.root)) as b:
            listing = set(self.root.iterdir())
            turn(a, "u", "same", QUOTE)
            turn(b, "u", "same", NEXT)
            self.assertEqual(management.list_memories(a, "u")[0]["value"], QUOTE)
            self.assertEqual(management.list_memories(b, "u")[0]["value"], NEXT)
            self.assertEqual(set(self.root.iterdir()), listing)
            with closing(a.connect()) as db:
                self.assertEqual(db.execute("PRAGMA database_list").fetchone()[2], "")
        with self.assertRaises(VaultError):
            a.connect()

    def test_edit_rejects_management_commands_cross_subjects_dates_and_hidden_values(self):
        turn(self.handle, self.uid, "one")
        rows = management.list_memories(self.handle, self.uid)
        wrapped = self.code[:26] + "\u200b " + self.code[26:]
        self.assertTrue(contains_code(wrapped))
        for text in ("请删除之前的记忆", "我想编辑我的档案", "我同事喜欢花生", "我喜欢拼图。我的地址是演示路",
                     "我的家庭住址是演示路", "我喜欢桥牌，2026年2月10日和2026年3月20日分别嗜好",
                     "我喜欢下周去放风筝", "我喜欢字母" + wrapped, "我明天很高兴", "我喜欢山楂，please forget me"):
            with self.assertRaises(ValueError):
                management.correct_memory(self.handle, self.uid, "one", text)
        self.assertEqual(management.list_memories(self.handle, self.uid), rows)
        turn(self.handle, self.uid, "name", "小野", key="preferred_name")
        with self.assertRaises(ValueError):
            management.correct_memory(self.handle, self.uid, "name", "我朋友叫小星")
        with self.assertRaises(ValueError):
            management.correct_memory(self.handle, self.uid, "name", "请不要再叫我小星")
        management.correct_memory(self.handle, self.uid, "name", "小禾")
        turn(self.handle, self.uid, "key", "我喜欢submarines", key="favorite_submarines")
        with self.assertRaises(ValueError):
            management.correct_memory(self.handle, self.uid, "key", "我喜欢热气球")

    def test_confirmed_support_edit_stays_support_and_no_other_user_is_changed(self):
        path = self.root / "shared-cli.sqlite3"
        for uid in ("a", "b"):
            turn(path, uid, "one", "以后请先听我说", key="support_preference")
        with self.assertRaises(ValueError):
            management.correct_memory(path, "a", "one", "我喜欢拼图")
        management.correct_memory(path, "a", "one", "今后请先陪我安静一会儿")
        updated = management.list_memories(path, "a")[0]
        self.assertEqual(updated["kind"], "support")
        self.assertTrue(updated["source_turn_id"].startswith("edit_"))
        management.forget(path, "a")
        self.assertEqual(management.list_memories(path, "b")[0]["value"], "以后请先听我说")
        with closing(sqlite3.connect(path)) as db:
            self.assertEqual(db.execute("SELECT user_id FROM memory_turns").fetchall(), [("b",)])

    def test_process_restart_exclusive_lease_and_interrupted_transaction(self):
        turn(self.handle, self.uid, "one")
        script = """
import os, sys
from pathlib import Path
from web_profiles import restore_profile
from profile_vault import ProfileBusy
p = restore_profile(Path(sys.argv[1]), sys.stdin.read())
if p is None: sys.exit(3)
try:
    with p.database.lease(timeout=.1):
        db = p.database.connect()
        if db.execute("SELECT count(*) FROM memory_facts").fetchone() != (1,): sys.exit(4)
        db.execute("PRAGMA cache_size=3")
        db.execute("BEGIN IMMEDIATE")
        db.execute("DELETE FROM memory_facts")
        db.execute("CREATE TABLE simulate_crash (padding BLOB)")
        db.execute("INSERT INTO simulate_crash VALUES(zeroblob(200000))")
        os._exit(0)
except ProfileBusy:
    sys.exit(6)
"""
        def attempt():
            child = subprocess.run([sys.executable, "-c", script, str(self.root)], stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, input=self.code.encode(), cwd=ROOT, timeout=30)
            self.assertNotIn(self.code.encode(), child.stdout + child.stderr)
            return child.returncode
        with self.handle.lease():
            self.assertEqual(attempt(), 6)
        self.assertEqual(attempt(), 0)
        with self.handle.lease(timeout=.5):
            recovered = restore_profile(self.root, self.code)
            with closing(recovered.database.connect()) as db:
                self.assertEqual(db.execute("SELECT value FROM memory_facts").fetchall(), [(QUOTE,)])
                self.assertFalse(db.execute("SELECT 1 FROM sqlite_master WHERE name='simulate_crash'").fetchall())

    def test_natural_language_management_is_conservative(self):
        for request in ("请把我之前说的兴趣删掉", "删除我的地址", "请忘记我刚才的爱好", "我想清空所有记忆",
                        "请把这段记录忘掉", "Please forget what I told you.", "Can you delete my data?",
                        "我喜欢骑车，请忘掉刚才那句", "请忘掉拼图", "清掉聊天历史", "删除我提到的笔记",
                        "Please forget my favorite color", "I need you to delete everything", "forget me"):
            with self.subTest(request=request):
                self.assertEqual(management.memory_action(request), "forget")
        for request in ("修改一条记忆", "我想编辑我的档案", "请把我的记忆改一下", "Please edit your memory of my address"):
            self.assertEqual(management.memory_action(request), "edit")
        for request in ("Do not record this", "Don’t retain this", "请别记住我的爱好"):
            self.assertTrue(management.private_turn(request))
        for request in ("请别忘了明天比赛", "更正，我一月在哈尔滨", "我忘记带钥匙了",
                        "你是不是忘记我之前说的话了？", "帮我翻译“请删除我的地址”。",
                        "我想忘掉他", "Don't forget my appointment.", "删除这个文件里的说明。"):
            self.assertEqual(management.memory_action(request), "")
