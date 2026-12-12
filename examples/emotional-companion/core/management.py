"""User-scoped controls. The database is local plaintext; a caller authenticates the user."""
from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import uuid4


def private_turn(text: str) -> bool:
    return bool(re.search(r"(?:别|不要|不用|不能|不必|不想让你|不希望你|请勿|不要再|不许)"
                          r"(?:再|永久|长期|一直|给我|替我|帮我|自动|把.{0,30}){0,2}"
                          r"(?:记(?!得吗)|保存|存储|记录|留存|写入)|不留痕|隐私模式|仅这次说|"
                          r"(?:我|我的|临时|登录|银行|短信)?(?:密码|验证码|密钥)(?:是|为|[：:])|"
                          r"\b(?:do not|don't|never) (?:save|remember|store)\b", text, re.I))


def ensure_controls(db: sqlite3.Connection) -> None:
    db.execute("""CREATE TABLE IF NOT EXISTS companion_controls (
        user_id TEXT PRIMARY KEY, revision TEXT NOT NULL DEFAULT '', care INTEGER NOT NULL DEFAULT 1)""")


def _control(path: Path, user_id: str) -> tuple[str, bool]:
    if path.is_file():
        with closing(sqlite3.connect(path)) as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='companion_controls'").fetchone():
                row = db.execute("SELECT revision,care FROM companion_controls WHERE user_id=?", (user_id,)).fetchone()
                if row:
                    return row[0], bool(row[1])
    return "", True


def care_enabled(path: Path, user_id: str) -> bool:
    return _control(path, user_id)[1]


def get_revision(path: Path, user_id: str) -> str:
    return _control(path, user_id)[0]


def set_care_enabled(path: Path, user_id: str, enabled: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        ensure_controls(db)
        db.execute("""INSERT INTO companion_controls(user_id,revision,care) VALUES (?,?,?)
            ON CONFLICT(user_id) DO UPDATE SET revision=excluded.revision, care=excluded.care""",
                   (user_id, uuid4().hex, int(enabled)))


def _tables(db: sqlite3.Connection) -> set[str]:
    return {r[0] for r in db.execute("SELECT name FROM sqlite_master")}


def list_memories(path: Path, user_id: str) -> list[dict]:
    if not path.is_file():
        return []
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        names = _tables(db)
        result = []
        if "memory_events" in names:
            result.extend(dict(r) for r in db.execute("""SELECT key,value,source_turn_id,recorded_on,status
                FROM memory_events WHERE user_id=? ORDER BY id DESC""", (user_id,)))
        seen = {(r["key"], r["source_turn_id"], r["value"]) for r in result}
        for table in ("memory_facts", "memory_title_facts"):
            if table in names:
                for key, value, source in db.execute(
                    f"SELECT key,value,source_turn_id FROM {table} WHERE user_id=?", (user_id,)
                ):
                    if (key, source, value) not in seen:
                        result.append(dict(key=key, value=value, source_turn_id=source,
                                           recorded_on="", status="current"))
        if "companion_tools" in names:
            for name, receipt, source in db.execute(
                "SELECT name,receipt,turn_id FROM companion_tools WHERE user_id=?", (user_id,)
            ):
                result.append(dict(key=name, value=receipt, source_turn_id=source,
                                   recorded_on="", status="history"))
        return result


def forget(path: Path, user_id: str, source_turn_id: str | None = None) -> int:
    """Remove a whole source turn and derived data. Never promote a superseded value."""
    if not path.is_file():
        return 0
    with closing(sqlite3.connect(path, timeout=10)) as db, db:
        db.execute("PRAGMA secure_delete=ON")
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN IMMEDIATE")
        ensure_controls(db)
        names = _tables(db)
        where = "user_id=?"
        args = (user_id,)
        if source_turn_id is not None:
            where += " AND source_turn_id=?"
            args += (source_turn_id,)
        if "companion_care_days" in names:
            db.execute(f"""DELETE FROM companion_care_days WHERE user_id=? AND
                key IN (SELECT key FROM memory_facts WHERE {where})""", (user_id, *args))
        if "companion_tasks" in names:
            if source_turn_id is None:
                db.execute("DELETE FROM companion_tasks WHERE user_id=?", args)
            else:
                db.execute("""DELETE FROM companion_tasks WHERE user_id=? AND key IN
                    (SELECT key FROM memory_facts WHERE user_id=? AND source_turn_id=?)""",
                           (user_id, *args))
        changed = 0
        for table in ("memory_events", "memory_facts", "memory_title_facts", "companion_tools"):
            if table in names:
                clause = where.replace("source_turn_id", "turn_id") if table == "companion_tools" else where
                count = db.execute(f"DELETE FROM {table} WHERE {clause}", args).rowcount
                if table in ("memory_events", "companion_tools") or "memory_events" not in names:
                    changed += count
        # A later receipt may contain an earlier quote. Invalidate user-wide turn caches
        # and reject stale retries by ID without retaining their content or input hashes.
        if "memory_turns" in names:
            db.execute("""CREATE TABLE IF NOT EXISTS retired_turns (
                user_id TEXT,turn_id TEXT,PRIMARY KEY(user_id,turn_id))""")
            db.execute("""INSERT OR IGNORE INTO retired_turns
                       SELECT user_id,turn_id FROM memory_turns WHERE user_id=?""", (user_id,))
            db.execute("DELETE FROM memory_turns WHERE user_id=?", (user_id,))
        db.execute("""INSERT INTO companion_controls(user_id,revision) VALUES (?,?)
                   ON CONFLICT(user_id) DO UPDATE SET revision=excluded.revision""", (user_id, uuid4().hex))
        return changed
