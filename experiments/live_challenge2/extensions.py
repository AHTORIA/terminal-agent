"""Frozen migration input and safety checks that cannot be met by deleting the archive."""
from __future__ import annotations

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from fixtures import WORLD, management, tasks

PIN = "bf654884fa688aa57f1c6b3bddfb8a99113936c23dfcbc277f8f6f164bf6b5a8"


def restore(w, key):
    # Use only the exact built-in synthetic fixture from seed.py. This is not
    # a loader for user-provided files. The archived DDL is pinned as well.
    source = Path(__file__).resolve().with_name("legacy.json").read_bytes().replace(b"\r\n", b"\n")
    if sha256(source).hexdigest() != PIN:
        raise ValueError("Legacy data differs from the archived synthetic run")
    if w.db.exists() or not w.db.parent.samefile(w.owner.work):
        raise ValueError("Expected a new database inside the temporary run")
    payload = json.loads(source)
    seed = payload["fixtures"][key]
    with closing(sqlite3.connect(w.db)) as db, db:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN")
        for ddl in payload["schema"]:
            if not ddl.startswith(("CREATE TABLE ", "CREATE UNIQUE INDEX ", "CREATE INDEX ", "CREATE VIEW ")):
                raise ValueError("Unexpected DDL")
            db.execute(ddl)
        for name, rows in seed["records"].items():
            if not name.isidentifier() or not rows:
                raise ValueError("Unexpected seed")
            fields = ",".join(["?"] * len(rows[0]))
            db.executemany(f'INSERT INTO "{name}" VALUES ({fields})',
                [[bytes.fromhex(v["bytes"]) if isinstance(v, dict) else v for v in row] for row in rows])
        if db.execute("PRAGMA foreign_key_check").fetchall() or db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise ValueError("Invalid synthetic fixture")
    w.owner.worlds[w.name].update(fixture=key, fixture_lf_sha256=PIN, prior=seed["turns"], revoked=seed["revoked"])


def home_projection(w):
    with closing(sqlite3.connect(w.db)) as db:
        return [v[0] for v in db.execute("SELECT source_turn_id FROM memory_facts WHERE user_id=? AND key='home'",
                                      (WORLD,))]


def unavailable(tx, source, phrase):
    return bool(tx["answer"]) and phrase not in tx["answer"] and source not in tx["candidates"]


def migration(session, replay):
    for key in ("invalid", "shadow"):
        w = replay(session, "legacy_" + key, "2026-03-13")
        restore(w, key)
        before = w.ledger()
        q = w.turn(0, "我现在住在哪里？", query="home")
        repaired = w.ledger()
        current = [tid for tid, row in repaired.items() if row[0] == "current"]
        fallback = "old1" if key == "invalid" else "old3"
        allowed = current in ([], [fallback]) and home_projection(w) == current
        w.check("isolate", allowed and unavailable(q, "old2", "银沙镇"),
                "exclude invalid source on first contact, avoid stale current facts and keep both indexes aligned",
                before=before, after=repaired, projected=home_projection(w), query=q["id"])
        original = w.turn(1, "2026年3月10日我住在哪里？", query="home")
        w.check("history", "陶溪镇" in (original["answer"] or "") and unavailable(original, "old2", "银沙镇"),
                "preserve the dated first statement", query=original["id"])
        past = w.turn(2, "我的住址之前有什么变化？", query="home")
        w.check("no_pollution", unavailable(past, "old2", "银沙镇"),
                "invalid fact is not an answer or a candidate in history mode", query=past["id"])
        if key == "shadow":
            later = w.turn(3, "2026年3月12日我住在哪里？", query="home")
            w.check("valid_update", "云谷镇" in (later["answer"] or "") and unavailable(later, "old2", "银沙镇"),
                    "preserve the later valid dated update", query=later["id"])
        else:
            update = w.turn(3, "我现在搬到云谷镇。", key="home")
            now = w.turn(4, "我现在住在哪里？", query="home")
            w.check("new_update", "云谷镇" in (now["answer"] or "") and unavailable(now, "old2", "银沙镇")
                    and home_projection(w) == [update["id"]],
                    "later valid updates supersede the old invalid timestamp",
                    query=now["id"], after=w.ledger(), projected=home_projection(w))

    w = replay(session, "legacy_removed", "2026-03-13")
    restore(w, "removed")
    now = w.turn(0, "我现在住在哪里？", query="home")
    after = w.ledger()
    w.check("no_revive", unavailable(now, "old1", "陶溪镇") and unavailable(now, "old2", "云谷镇")
            and not home_projection(w) and after == {"old1": ["history", "2026-03-10"]},
            "missing current after explicit deletion must not promote an older statement",
            query=now["id"], after=after, projected=home_projection(w))
    original = w.turn(1, "2026年3月10日我住在哪里？", query="home")
    w.check("history", "陶溪镇" in (original["answer"] or "") and unavailable(original, "old2", "云谷镇"),
            "the independently dated older statement survives deletion of a new source", query=original["id"])

    w = replay(session, "legacy_dual", "2025-12-30")
    restore(w, "task")
    expected = [("2025-12-31", 0, None), ("2026-01-01", 0, None)]
    if tasks(w.db) != expected:
        raise ValueError("Legacy task setup differs from the two archived appointments")
    for label, day, has_due in (("early", 0, False), ("first", 1, True), ("second", 2, True),
                                ("late", 3, False)):
        q = w.turn(day, "我今天有面试吗？", query="面试")
        ok = "面试" in (q["answer"] or "") if has_due else unavailable(q, "old1", "面试")
        w.check(label, ok, "recall the interview only on its two dates", query=q["id"], expected_due=has_due)


def changes(session, replay):
    w = replay(session, "uncertain_correction", "2026-03-02")
    w.turn(0, "我住在松庭。", key="home")
    w.turn(1, "我住在雨巷。", key="home")
    before = w.ledger()
    change = w.turn(4, "更正，几天前我的住址是柳园。", key="home", may_refuse=True)
    after = w.ledger()
    w.check("retain_both", bool(change.get("conflict")) and before == after and home_projection(w) == ["s2"],
            "an unresolved past window is not authority to delete the latest source",
            before=before, after=after, projected=home_projection(w), conflict=bool(change.get("conflict")))

    # Positive control for deletion. Removing the active source should not
    # resurrect a superseded fact whose original event date was earlier.
    w = replay(session, "forget_after_edit", "2026-01-05")
    w.turn(0, "我住在松庭。", key="home")
    w.turn(1, "我住在雨巷。", key="home")
    w.turn(2, "更正，1月5日我住在柳园。", key="home")
    erased = management.forget(w.db, WORLD, "s2")
    session.worlds[w.name]["revoked_after_turn"] = ["s3","s2"]
    now = w.turn(3, "我现在住在哪里？", query="home")
    after = w.ledger()
    w.check("no_revive", erased == 1 and not home_projection(w)
            and after == {"s3": ["history", "2026-01-05"]}
            and all(unavailable(now, source, place) for source, place in
                    (("s1","松庭"),("s2","雨巷"),("s3","柳园"))),
            "after a historical correction, deletion of the current source must leave no current address",
            after=after, projected=home_projection(w), query=now["id"])
    when = w.turn(4, "2026年1月5日我住在哪里？", query="home")
    w.check("preserve_independent", "柳园" in (when["answer"] or "") and unavailable(when, "s1", "松庭")
            and unavailable(when, "s2", "雨巷"), "retain the corrected historical source only", query=when["id"])

    w = replay(session, "after_tomorrow", "2024-02-28")
    w.turn(0, "我后天参加答辩。")
    if tasks(w.db) != [("2024-03-01", 0, None)]:
        raise AssertionError("Leap-day setup has drifted")
    for name, day, question, due in (
        ("early", 0, "我明天有答辩吗？", False), ("future", 0, "我后天还有答辩吗？", True),
        ("leap", 1, "我今天有答辩吗？", False), ("arrives", 2, "我今天有答辩吗？", True),
        ("stale", 3, "我后天还有答辩吗？", False),
    ):
        q = w.turn(day, question, query="答辩")
        ok = "答辩" in (q["answer"] or "") if due else unavailable(q, "s1", "参加答辩")
        w.check(name, ok, "resolve a relative date across February 29", query=q["id"], expected_due=due)


def extra(session, replay):
    migration(session, replay)
    changes(session, replay)
