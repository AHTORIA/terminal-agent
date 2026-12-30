"""A revoked name cannot come back through the old writer or a replayed lookup."""
from contextlib import closing
from pathlib import Path
import json
import sqlite3
import tempfile
import unittest

from core.memory import process_memory_turn
from core.schema import AgentState, DataConflict, ResponsePlan
from test_critic_routes import ScriptedModel, structured


class NameReceiptTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "names.sqlite3"
        self.turn("initial", "以后叫我风铃。", "风铃")
        self.turn("lookup", "我之前说要怎么叫我？", terms=["preferred_name"])
        self.turn("same", "以后叫我风铃。", "风铃")
        self.turn("other", "你好。")
        self.turn("initial", "以后叫我风铃。", "风铃", user="b")

    def turn(self, key, text, name=None, user="a", terms=()):
        state = AgentState(user_id=user, turn_id=key, user_input=text,
                           plan=ResponsePlan(intent="回应", tone="平和", steps=["回应"]))
        fields = {"facts": [{"key": "preferred_name", "value": name}] if name else [],
                  "lookup_terms": list(terms)}
        model = ScriptedModel(messages=iter([structured("MemoryProposal", fields)]))
        return process_memory_turn(state, model, self.path)

    def db_rows(self, user="a"):
        with closing(sqlite3.connect(self.path)) as d:
            rows = {key: (fingerprint, data) for key, fingerprint, data in d.execute(
                "SELECT turn_id,input_hash,result FROM memory_turns WHERE user_id=?", (user,))}
            source = d.execute("SELECT value,source_turn_id FROM memory_facts WHERE user_id=? AND key='preferred_name'",
                               (user,)).fetchone()
            return rows, source

    def test_rename_invalidates_old_writes_and_reads_but_not_another_user_or_turn(self):
        before, previous = self.db_rows()
        peer = self.db_rows("b")
        self.assertEqual(previous, ("风铃", "same"))
        self.assertIn("风铃", before["lookup"][1].decode())
        self.turn("edit", "改叫我松竹。", "松竹")
        after, current = self.db_rows()
        self.assertEqual(current, ("松竹", "edit"))
        self.assertEqual(peer, self.db_rows("b"))
        self.assertEqual(before["other"], after["other"])
        for key in ("initial", "lookup", "same"):
            fingerprint, raw = after[key]
            self.assertNotEqual(len(fingerprint), 32)
            self.assertNotIn("风铃", raw.decode())
            self.assertEqual(json.loads(raw), {"extracted_memories": [], "retrieved_memories": []})
        with self.assertRaises(DataConflict):
            self.turn("initial", "以后叫我风铃。", "风铃")
        with self.assertRaises(DataConflict):
            self.turn("lookup", "我之前说要怎么叫我？", terms=["preferred_name"])
        self.assertEqual(current, self.db_rows()[1])

    def test_remove_and_readd_cannot_resurrect_old_lookup(self):
        stop = "以后别叫我风铃了。"
        self.turn("withdraw", stop)
        after, active = self.db_rows()
        self.assertIsNone(active)
        self.assertNotIn("风铃", b"".join(r[1] for r in after.values()).decode())
        self.turn("new", "以后叫我风铃。", "风铃")
        self.turn("withdraw", stop)
        with self.assertRaises(DataConflict):
            self.turn("lookup", "我之前说要怎么叫我？", terms=["preferred_name"])
        self.assertEqual(self.db_rows()[1], ("风铃", "new"))

    def test_different_target_and_unchanged_value_preserve_queries(self):
        before, _ = self.db_rows()
        self.turn("unrelated", "以后别叫我风了。")
        self.turn("nochange", "请叫我风铃。", "风铃")
        after, _ = self.db_rows()
        self.assertEqual(before["lookup"], after["lookup"])

    def test_unreadable_name_receipt_blocks_change_atomically(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE memory_turns SET result=? WHERE user_id='a' AND turn_id='lookup'",
                       (b'{"retrieved_memories":[{"key":"preferred_name"',))
        before = self.db_rows()
        with self.assertRaises(DataConflict):
            self.turn("remove", "请以后别叫我风铃了。")
        self.assertEqual(self.db_rows(), before)

    def test_late_proposal_does_not_overwrite_newer_version_even_if_name_returned(self):
        state = AgentState(user_id="a", turn_id="slow", user_input="以后叫我雪晴。",
                           plan=ResponsePlan(intent="回应", tone="平和", steps=["回应"]))

        def propose():
            self.turn("mid", "以后叫我水仙。", "水仙")
            self.turn("back", "以后叫我风铃。", "风铃")
            yield structured("MemoryProposal", {"facts": [{"key": "preferred_name", "value": "雪晴"}], "lookup_terms": []})

        with self.assertRaises(DataConflict):
            process_memory_turn(state, ScriptedModel(messages=propose()), self.path)
        rows, current = self.db_rows()
        self.assertEqual(current, ("风铃", "back"))
        self.assertNotIn("slow", rows)
        self.assertIn("风铃", rows["back"][1].decode())

    def test_current_write_and_read_replay_remain_idempotent_without_another_call(self):
        for key, text, terms in (("same", "以后叫我风铃。", []), ("lookup", "我之前说要怎么叫我？", ["preferred_name"])):
            previous = self.turn(key, text, terms=terms)
            before = self.db_rows()
            model = ScriptedModel(messages=iter([]))
            state = AgentState(user_id="a", turn_id=key, user_input=text,
                               plan=ResponsePlan(intent="回应", tone="平和", steps=["回应"]))
            self.assertEqual(previous, process_memory_turn(state, model, self.path))
            self.assertFalse(model.requests)
            self.assertEqual(before, self.db_rows())

    def test_upgrade_detects_already_stale_receipts_without_migrating_on_read(self):
        # A legacy writer corrected the value before the PR was installed.
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE memory_facts SET value='雪青', source_turn_id='import' "
                       "WHERE user_id='a' AND key='preferred_name'")
        before = self.db_rows()
        for key, text in (("lookup", "我之前说要怎么叫我？"), ("initial", "以后叫我风铃。")):
            with self.subTest(key=key), self.assertRaises(DataConflict):
                self.turn(key, text)
        self.assertEqual(self.db_rows(), before)
        latest = self.turn("new", "之前你怎么叫我？", terms=["preferred_name"])
        self.assertEqual([m.value for m in latest["retrieved_memories"]], ["雪青"])

    def test_write_barrier_failure_leaves_fact_and_receipts_intact(self):
        before = self.db_rows()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TRIGGER interrupted BEFORE UPDATE ON memory_turns BEGIN SELECT RAISE(IGNORE); END")
        with self.assertRaises(DataConflict):
            self.turn("withdraw", "以后别叫我风铃了。")
        self.assertEqual(self.db_rows(), before)

    def test_mixed_receipt_cannot_be_replayed_but_current_companion_fact_survives(self):
        state = AgentState(user_id="a", turn_id="both", user_input="我的手账是蓝色的。",
                           plan=ResponsePlan(intent="倾听", tone="自然", steps=["倾听"]))
        fields = {"facts": [{"key": "journal", "value": "我的手账是蓝色的"}],
                  "lookup_terms": ["preferred_name"]}
        report = process_memory_turn(state, ScriptedModel(messages=iter([structured("MemoryProposal", fields)])),
                                     self.path)
        self.assertIn("风铃", str(report["retrieved_memories"]))
        self.turn("withdraw", "请以后别再叫我风铃了。")
        with self.assertRaises(DataConflict):
            self.turn("both", "我的手账是蓝色的。")
        reread = self.turn("journal", "我的手账什么颜色？", terms=["journal"])
        self.assertEqual([m.value for m in reread["retrieved_memories"]], ["我的手账是蓝色的"])
