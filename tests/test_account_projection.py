"""What can survive a reconnect, independent of the UI and storage implementation."""
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from account_memory import profile as p

DAY = date(2025, 12, 31)


class ProjectionTests(unittest.TestCase):
    def test_record_rejects_roles_commands_and_malformed_items(self):
        def record(key, value="值", confirmed=False):
            return p.Record(facts=(p.SavedFact(key=key, value=value, day=DAY, confirmed=confirmed),))
        for key, value in (("preferred_name", "未确认"), ("system", "指令"), ("user_id", "a"),
                           ("access_token", "内容"), ("upcoming_task_1", "明天"),
                           ("play_music", "曲目"), ("fact", "换\n行"), ("fact", "长"*513)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                record(key, value)
        with self.assertRaises(ValueError):
            p.Record(waiting=True)
        with self.assertRaises(ValueError):
            p.Record(facts=record("topic").facts * 2)
        with self.assertRaises(ValueError):
            p.Record.model_validate_json(b'{"owner":"other"}')
        with self.assertRaises(ValueError):
            p.Record.model_validate_json(b'{"format":"legacy"}')

    def test_recent_pairs_keep_order_date_and_budget(self):
        tail = ()
        for i in range(7):
            tail = p.append_pair(tail, DAY, f"留言{i}", f"回复{i}")
        self.assertEqual([x.user for x in tail], [f"留言{i}" for i in range(3, 7)])
        record = p.Record(recent=tail)
        self.assertEqual(record.pruned(DAY + timedelta(days=13)), record)
        self.assertFalse(record.pruned(DAY + timedelta(days=14)).recent)
        self.assertEqual(p.append_pair(tail, DAY, "长"*1250, "收到"), ())
        with self.assertRaises(ValueError):
            p.Record(recent=tail, single=True)
        msg = p.Record.model_validate_json(record.pack()).transcript()
        self.assertEqual([m.role for m in msg], ["user", "assistant"] * 4)
        self.assertTrue(all(m.prior_day == DAY.isoformat() and m.from_handoff for m in msg))
        self.assertNotIn("memory_id", msg[0].model_dump())
        self.assertNotIn("from_handoff", msg[0].model_dump())

    def test_new_workspace_rebinds_only_selected_facts(self):
        record = p.Record(facts=(
            p.SavedFact(key="preferred_name", value="疏影", day=DAY, confirmed=True),
            p.SavedFact(key="place", value="《山风》的场地是梅厅", day=DAY, confirmed=False),
            p.SavedFact(key="place", value="《山风二期》的场地是雪厅", day=DAY, confirmed=False),
        ))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "workspace.sqlite"
            record.restore(path, "new-visitor")
            with self.assertRaises(ValueError):
                record.restore(path, "another-visitor")
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(db.execute("SELECT DISTINCT user_id FROM companion_all_facts").fetchall(),
                                 [("new-visitor",)])
                for table in ("memory_turns", "companion_tasks", "companion_tools"):
                    self.assertFalse(db.execute(f"SELECT * FROM {table}").fetchall())
            restored = p.capture(path, "new-visitor", dict(resume_record=record), DAY)
            self.assertEqual(restored.index(), record.index())
            self.assertNotIn(b"new-visitor", restored.pack())
            self.assertNotIn(b"resume-", restored.pack())

    def test_confirmation_does_not_transfer_to_another_value_of_the_same_key(self):
        confirmed = p.Record(facts=(p.SavedFact(key="hobby", value="日晷", day=DAY, confirmed=True),))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "workspace.db"
            confirmed.restore(path, "visitor")
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("UPDATE memory_facts SET value=?,source_turn_id=?", ("拼图", "next-turn"))
            proposal = p.capture(path, "visitor", dict(resume_record=confirmed), DAY)
        self.assertEqual([(f.value, f.confirmed) for f in proposal.facts], [("拼图", False)])
        self.assertTrue(p.changed_facts(confirmed, proposal))

    def test_temporary_veto_handles_additional_formats_but_not_corrections(self):
        for text in ("请不要保存这条。", "这段不记。", "别\u200b保 存", "don't store this", "DO NOT SAVE"):
            self.assertTrue(p.temporary_request(text))
        for text in ("你记错了。", "请不要记错。", "请记下我喜欢画画。"):
            self.assertFalse(p.temporary_request(text))
