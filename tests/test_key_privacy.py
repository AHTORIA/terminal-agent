"""Synthetic field provenance regressions. Standard library, in-memory SQLite only."""
from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
import unittest


CORE = Path(__file__).resolve().parents[1] / "examples/emotional-companion/core"
SPEC = spec_from_file_location("key_privacy", CORE / "key_privacy.py")
privacy = module_from_spec(SPEC)
SPEC.loader.exec_module(privacy)


def state(history=(), *, intent="倾听", tone="平和", steps=("回应",)):
    return SimpleNamespace(user_id="a", chat_history=[SimpleNamespace(content=s) for s in history],
                           plan=SimpleNamespace(intent=intent, tone=tone, steps=steps))


SCHEMA = """
CREATE TABLE memory_events (
    id INTEGER PRIMARY KEY, user_id TEXT, key TEXT, owner TEXT, value TEXT,
    source_turn_id TEXT, recorded_on TEXT, event_on TEXT, kind TEXT, status TEXT,
    UNIQUE(user_id,key,owner,source_turn_id));
CREATE UNIQUE INDEX current_event ON memory_events(user_id,key,owner) WHERE status='current';
CREATE TABLE memory_topics (user_id TEXT, token TEXT, event_id INTEGER REFERENCES memory_events(id) ON DELETE CASCADE);
CREATE TABLE memory_facts (user_id TEXT, key TEXT, value TEXT, source_turn_id TEXT, PRIMARY KEY(user_id,key));
CREATE TABLE memory_title_facts (user_id TEXT, title TEXT, key TEXT, value TEXT, source_turn_id TEXT,
                                  PRIMARY KEY(user_id,title,key));
CREATE TABLE memory_turns (user_id TEXT, turn_id TEXT, result BLOB);
CREATE TABLE companion_tools (user_id TEXT, turn_id TEXT, receipt TEXT);
CREATE TABLE companion_care_days (user_id TEXT, day TEXT, key TEXT, turn_id TEXT);
CREATE TABLE companion_tasks (user_id TEXT, key TEXT, PRIMARY KEY(user_id,key));
"""


class NewWrite(unittest.TestCase):
    def test_planner_and_history_are_not_key_evidence_for_another_quote(self):
        quote = "那里离车站很近。"
        contexts = [state(["我在Mira47上班。"]), state(intent="谈谈 Mira47 的通勤。"),
                    state(tone="理解在Mira47工作的人"), state(steps=["问起Mira47附近的交通。"])]
        for s in contexts:
            guard = privacy.KeyGuard(s)
            for key in ("commute_mira47", "mira47", "closest_mira_47", "commutemira47",
                        "near_m_i_r_a_4_7_station"):
                with self.subTest(key=key):
                    self.assertFalse(guard.allows(key, quote))
                    self.assertIsNone(guard.protect(key, quote))  # no verified occupancy
                    self.assertTrue(guard.allows(key, "Mira47 旁边有一站。"))
                    self.assertFalse(guard.allows(key, "Mira470 旁边有一站。"))
            self.assertTrue(guard.allows("commute_mira470", quote))

    def test_normalisation_and_literal_authority(self):
        for variant in ("MIRA47", "Míra47", "Ｍｉｒａ４７", "Mi\u200bra47", "Mira-47",
                        "MiRa_47", "Mira 47", "Ｍｉｒａ．４７"):
            with self.subTest(variant=variant):
                guard = privacy.KeyGuard(state([f"公司是{variant}。"]))
                self.assertFalse(guard.allows("commute_mira47", "车站"))
                self.assertTrue(guard.allows("commute_mira47", "我在Mira47上班"))
                self.assertTrue(guard.allows("commute_mira47", variant))

    def test_private_names_and_numbers(self):
        pairs = [
            ("I work at polaris.", "team_polaris"),
            ("My nickname is Raven.", "raven_city"),
            ("上次提到的rainbird。", "work_rain_bird"),
            ("公司叫 mira ，那里靠海。", "group_mira"),
            ("我之前在Mira47工作。", "commute_mira"),
            ("请叫我Ann", "ann_address"),
            ("今天要改手机号 135-1234-5678", "mobile_13512345678"),
            ("我的号码是 18512345678", "support_preference_18512345678"),
            ("User file B29", "office_b_29"),
            ("我在X7上班", "office_x7"),
        ]
        for text, key in pairs:
            with self.subTest(key=key):
                self.assertFalse(privacy.KeyGuard(state([text])).allows(key, "接下来再谈"))
        self.assertTrue(privacy.KeyGuard(state(["请叫我Ann"])).allows("annual_goal", "练琴"))
        self.assertTrue(privacy.KeyGuard(state(["B29"])).allows("club29", "社团"))

    def test_regular_fields_and_known_identifiers(self):
        normal = ["workplace", "preferred_name", "reply_length", "support_preference_3",
                  "commute_time", "annual_goal", "favorite_book", "note0", "project2",
                  "coding_language", "preferred_greeting", "reading_goal", "dissertation_hall",
                  "response_style", "new_unlisted_attribute", "guitar_practice",
                  "project_15", "topic_5", "task_423", "html5", "field2", "version_v2"]
        guard = privacy.KeyGuard(state(["I enjoy reading and guitar practice.", "My favorite book is Time.",
                                        "Please remember my workplace and my nickname."]),
                                 [*normal, "office_mira47", "place_terra_67"])
        for key in normal:
            with self.subTest(key=key):
                self.assertEqual(guard.protect(key, "这里乘车方便"), key)
        self.assertFalse(guard.allows("commute_mira47", "车站"))
        self.assertFalse(guard.allows("commute_terra67", "车站"))
        self.assertFalse(guard.allows("bad-key", "车站"))

    def test_model_projection_only_changes_a_key(self):
        original = dict(key="commute_mira47", value="那里离车站很近", event_on="2026-07",
                        recorded_on="2026-08-02", source_turn_id="turn_a", historical=True, kind="fact")
        wire = privacy.for_model(original)
        self.assertEqual(wire, dict(original, key="memory_entry"))
        self.assertEqual(original["key"], "commute_mira47")
        self.assertIsNot(original, wire)
        repeated = dict(original, value="Mira47附近有车站")
        self.assertEqual(privacy.for_model(repeated), repeated)
        for key in ("preferred_name", "support_preference_3", "reply_length", "topic_5", "project_22",
                    "upcoming_task_2bcd12345678901a", "set_reminder", "play_music"):
            self.assertEqual(privacy.for_model(dict(original, key=key))["key"], key)

    def test_model_task_and_missing_metadata(self):
        task = dict(key="legacy_terra82", quote="明天去车站", due_on="2026-07-05", source_turn_id="s2")
        self.assertEqual(privacy.for_model(task), dict(task, key="memory_entry"))
        task["quote"] = "明天去Terra82"
        self.assertEqual(privacy.for_model(task), task)
        self.assertEqual(privacy.for_model({"name": "play_music"}), {"name": "play_music"})
        self.assertEqual(privacy.for_model({"key": "bad\nname"}), {"key": "memory_entry"})
        self.assertEqual(privacy.for_model({"key": "code_nova49"}), {"key": "memory_entry"})


class Projections(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:", isolation_level=None)
        self.addCleanup(self.db.close)
        self.db.executescript("PRAGMA foreign_keys=ON;" + SCHEMA)
        self.db.execute("BEGIN IMMEDIATE")

    def event(self, key, value, source, *, uid="a", owner="", status="current"):
        row = self.db.execute("""INSERT INTO memory_events
            VALUES(NULL,?,?,?,?,?,'2026-05-10','2026-04','fact',?)""",
                              (uid, key, owner, value, source, status))
        if status == "current":
            if owner:
                self.db.execute("INSERT INTO memory_title_facts VALUES(?,?,?,?,?)",
                                (uid, owner, key, value, source))
            else:
                self.db.execute("INSERT INTO memory_facts VALUES(?,?,?,?)", (uid, key, value, source))
        return row.lastrowid

    def keys(self, uid="a"):
        return [row[0] for row in self.db.execute(
            """SELECT key FROM memory_events WHERE user_id=? AND status='current' AND kind<>'task'
               GROUP BY key ORDER BY max(id) DESC LIMIT 80""", (uid,))]

    def snapshot(self):
        return self.db.execute("""SELECT id,user_id,owner,value,source_turn_id,recorded_on,event_on,kind,status
                                  FROM memory_events ORDER BY id""").fetchall()

    def test_concrete_new_turn_then_forget(self):
        self.event("workplace", "我在Mira47上班。", "s1")
        guard = privacy.KeyGuard(state(["我在Mira47上班。"], intent="继续聊Mira47"), self.keys(), db=self.db)
        quote = "那里离车站很近。"
        key = guard.protect("commute_mira47", quote)
        self.assertIsNotNone(key)
        self.assertNotIn("mira47", key)
        self.event(key, quote, "s2")
        self.assertEqual(privacy.revoke(self.db, "a", source_turn_id="s1"), {})
        for table in ("memory_events", "memory_facts"):
            self.db.execute(f"DELETE FROM {table} WHERE user_id='a' AND source_turn_id='s1'")
        self.assertEqual(self.keys(), [key])
        self.assertEqual(self.db.execute("SELECT value,source_turn_id FROM memory_facts").fetchall(),
                         [(quote, "s2")])

    def test_collision_checks_include_history_titles_and_batch(self):
        self.event("commute_entry_1", "历史", "old", status="history")
        self.event("commute_entry_2", "《书》的内容", "book", owner="《书》")
        self.event("commute_entry_4", "其他用户", "other", uid="b")
        guard = privacy.KeyGuard(state(["旧代号Mira47、Sora22。"]), db=self.db,
                                 reserved=["commute_entry_3"])
        alias = guard.protect("commute_mira47", "车站")
        self.assertEqual(alias, "commute_entry_4")
        self.assertEqual(alias, guard.protect("commute_mira47", "地铁"))
        self.assertNotEqual(alias, guard.protect("commute_sora22", "公园"))
        self.assertEqual(guard.protect("unlisted_key", "公园"), "unlisted_key")
        self.assertEqual(self.keys("b"), ["commute_entry_4"])

    def test_legacy_metadata_repaired_without_rebuilding_values_or_topics(self):
        self.event("employer", "我在Mira47上班。", "s1")
        key = "commute_mira47"
        old = self.event(key, "当时只走路。", "s0", status="history")
        current = self.event(key, "那里离车站很近。", "s2")
        self.event(key, "《计划》的附件。", "s3", owner="《计划》")
        self.event(key, "另一个人", "s2", uid="b")
        self.event("commute_entry_1", "另一个字段", "s4")
        self.db.executemany("INSERT INTO memory_topics VALUES('a',?,?)", [("走路", old), ("车站", current)])
        before = self.snapshot()
        renamed = privacy.revoke(self.db, "a", source_turn_id="s1", reserved=["commute_entry_2"])
        self.assertEqual(renamed, {key: "commute_entry_3"})
        self.assertEqual(before, self.snapshot())
        self.assertEqual(self.keys("b"), [key])
        self.assertNotIn(key, self.keys())
        for table in ("memory_events", "memory_facts", "memory_title_facts"):
            self.assertIsNone(self.db.execute(
                f"SELECT 1 FROM {table} WHERE user_id='a' AND key=?", (key,)).fetchone())
            self.assertIsNotNone(self.db.execute(
                f"SELECT 1 FROM {table} WHERE user_id='a' AND key=?", (renamed[key],)).fetchone())
        self.assertEqual(self.db.execute("""SELECT e.key,t.token,e.status FROM memory_topics t
            JOIN memory_events e ON t.event_id=e.id ORDER BY e.id""").fetchall(),
            [(renamed[key], "走路", "history"), (renamed[key], "车站", "current")])
        self.assertEqual(privacy.revoke(self.db, "a", source_turn_id="s1"), {})

    def test_keep_independent_restated_evidence_and_ordinary_names(self):
        self.event("workplace", "My workplace is Mira47.", "s1")
        self.event("commute_mira47", "我刚刚又去了Mira47。", "s2")
        self.event("workplace_address", "那里靠海", "s3")
        self.assertEqual(privacy.revoke(self.db, "a", source_turn_id="s1"), {})
        self.assertIn("commute_mira47", self.keys())
        self.assertIn("workplace_address", self.keys())

    def test_event_correction_only_touches_one_fact_from_a_batch(self):
        selected = self.event("employer_mira47", "原来在Mira47", "multi")
        self.event("second", "我的项目叫Trevi83", "multi")
        self.event("commute_mira47", "走路近", "s2")
        self.event("building_trevi83", "楼层很高", "s3")
        before = self.snapshot()
        names = privacy.revoke(self.db, "a", event_id=selected, replacement="现在换地方了")
        self.assertEqual(set(names), {"commute_mira47", "employer_mira47"})
        self.assertIn("building_trevi83", self.keys())
        self.assertEqual(before, self.snapshot())
        self.assertEqual(privacy.revoke(self.db, "b", event_id=selected), {})

    def test_replacement_is_its_own_authority(self):
        self.event("employer_mira47", "我在Mira47上班", "old")
        self.event("commute_mira47", "车站", "other")
        self.assertEqual(privacy.revoke(self.db, "a", source_turn_id="old",
                                        replacement="我现在偶尔去Ｍｉｒａ４７"), {})
        changed = privacy.revoke(self.db, "a", source_turn_id="old", replacement="我在Mira470上班")
        self.assertEqual(set(changed), {"employer_mira47", "commute_mira47"})

    def test_receipt_evidence_does_not_attribute_unrelated_retrievals(self):
        row = dict(extracted_memories=[dict(source_turn_id="gone", value="在Orbit42工作")],
                   retrieved_memories=[dict(source_turn_id="else", value="Vega92")])
        self.db.execute("INSERT INTO memory_turns VALUES('a','gone',?)", (json.dumps(row).encode(),))
        self.db.execute("INSERT INTO companion_tools VALUES('a','gone',?)",
                        (json.dumps(dict(arguments=dict(task="去Nova51取件"))),))
        self.event("entry_orbit42", "上班", "s1")
        self.event("near_nova51", "便利店", "s2")
        self.event("near_vega92", "花店", "s3")
        names = privacy.revoke(self.db, "a", source_turn_id="gone")
        self.assertEqual(set(names), {"entry_orbit42", "near_nova51"})
        self.assertEqual(len(set(names.values())), 2)
        self.assertIn("near_vega92", self.keys())

    def test_legacy_task_references_stay_consistent(self):
        self.event("office", "我家在Mira47", "s1")
        self.event("task_mira47", "明天去一趟", "s2")
        self.db.execute("INSERT INTO companion_tasks VALUES('a','task_mira47')")
        self.db.execute("INSERT INTO companion_care_days VALUES('a','day','task_mira47','s2')")
        names = privacy.revoke(self.db, "a", source_turn_id="s1")
        for table in ("companion_tasks", "companion_care_days"):
            self.assertEqual(self.db.execute(f"SELECT key FROM {table}").fetchone()[0], names["task_mira47"])
        self.assertIn(names["task_mira47"], self.keys())

    def test_pre_timeline_database(self):
        self.db.execute("DROP TABLE memory_events")
        self.db.execute("INSERT INTO memory_facts VALUES('a','workplace','我在Mira47上班','old')")
        self.db.execute("INSERT INTO memory_title_facts VALUES('a','《旧》','office_mira_47','近车站','survivor')")
        self.assertEqual(privacy.prompt_keys(self.db, "a", ["office_mira_47", "workplace"]), ["workplace"])
        names = privacy.revoke(self.db, "a", source_turn_id="old")
        self.assertIn("office_mira_47", names)
        self.assertEqual(self.db.execute("SELECT key,value,source_turn_id FROM memory_title_facts").fetchone(),
                         (names["office_mira_47"], "近车站", "survivor"))

    def test_existing_unverifiable_identifier_is_hidden_from_prompt_only(self):
        key = "commute_mira47"
        self.event(key, "我在Mira47上班", "old", status="history")
        self.event(key, "车站很近", "current")
        self.event(key, "Mira47", "else", uid="b")
        self.event("office_terra_82", "Ｔｅｒｒａ８２旁边", "clean")
        expected = ["topic_5", "office_terra_82", "preferred_name", "task_15", "project2", "event14",
                    "reading_list", "support_preference_2", "html5", "note0"]
        candidates = [key, *expected, "office_nova29", "bad-key"]
        changes = self.db.total_changes
        self.assertEqual(privacy.prompt_keys(self.db, "a", candidates), expected)
        self.assertEqual(privacy.prompt_keys(self.db, "b", [key]), [key])
        self.assertEqual(self.db.total_changes, changes)
        self.assertIn(key, self.keys())
        self.assertEqual(candidates[0], key)

    def test_duplicate_titles_need_their_own_current_evidence(self):
        key = "office_mira_4_7"
        self.event(key, "《甲》在Mira47", "t1", owner="《甲》")
        self.event(key, "《乙》在车站", "t2", owner="《乙》")
        self.assertEqual(privacy.prompt_keys(self.db, "a", [key]), [])
        self.assertEqual(privacy.prompt_keys(self.db, "a", []), [])

    def test_identifier_cannot_be_reconstructed_from_alias(self):
        def allocate(old):
            g = privacy.KeyGuard(state(["我在" + old + "上班"]), db=self.db)
            return g.protect("commute_" + old.lower(), "那里离车站很近")
        self.assertEqual(allocate("Orbit72"), allocate("Spectra33"))
        self.assertNotEqual(allocate("Orbit72"), "commute_orbit72")

    def test_recheck_generated_keys_after_joining_ordinary_words(self):
        for name, key in [("Entry1", "commute_entry1"), ("Username", "user_name")]:
            guard = privacy.KeyGuard(state(["我在" + name + "上班"]), db=self.db)
            hidden = guard.protect(key, "车站")
            self.assertNotEqual(hidden, key)
            self.assertNotIn(name.lower(), hidden.replace("_", ""))
            self.assertTrue(guard.allows(hidden, "车站"))
        self.event("office", "在Entry1工作", "old")
        self.event("commute_entry1", "车站", "later")
        names = privacy.revoke(self.db, "a", source_turn_id="old")
        self.assertEqual(names, {"commute_entry1": "commute_entry_2"})
        self.assertEqual(privacy.revoke(self.db, "a", source_turn_id="old"), {})

    def test_code_and_field_variants(self):
        # Development stress matrix, not a blind estimate of recall.
        n = 0
        for word in ("Atlas", "Entry", "Username", "Note", "Topic", "Cobalt", "Cloud", "Fjord"):
            for suffix in ("1", "47", "303", "8123"):
                code = word + suffix
                for visible in (code, code.upper(), word + "-" + suffix, word + "_" + suffix):
                    guard = privacy.KeyGuard(state([f"我在{visible}上班"]), db=self.db)
                    for pattern in (f"office_{code}", f"{code}_near", f"office_{word}_{suffix}", f"route{code}"):
                        key = pattern.lower()
                        n += 1
                        alias = guard.protect(key, "那儿离车站很近")
                        self.assertIsNotNone(alias)
                        self.assertNotEqual(key, alias)
                        self.assertNotIn(code.lower(), alias.replace("_", ""))
                        self.assertTrue(guard.allows(alias, "车站"))
        self.assertEqual(n, 512)
        conventional = privacy.KeyGuard(state(["沿用 topic_5 这个字段名。"]), ["topic_5"], db=self.db)
        self.assertEqual(conventional.protect("topic_5", "车站"), "topic_5")

    def test_transaction_and_target_required_rollback_restores_identity(self):
        self.event("office", "在Mira47", "s1")
        self.event("commute_mira47", "车站", "s2")
        self.db.commit()
        with self.assertRaises(ValueError):
            privacy.revoke(self.db, "a", source_turn_id="s1")
        self.db.execute("BEGIN IMMEDIATE")
        for invalid in ({}, {"event_id": 1, "source_turn_id": "s1"}):
            with self.assertRaises(ValueError):
                privacy.revoke(self.db, "a", **invalid)
        before = self.keys()
        privacy.revoke(self.db, "a", source_turn_id="s1")
        self.assertNotEqual(before, self.keys())
        self.db.rollback()
        self.assertEqual(before, self.keys())


if __name__ == "__main__":
    unittest.main()
