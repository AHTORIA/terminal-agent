"""Manual, source-checked edits of personal facts. No inferred deletion targets."""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import re
import sqlite3
import unicodedata
from uuid import uuid4

from . import name_control
from .schema import DataConflict


@dataclass(frozen=True)
class Fact:
    user: str
    title: str
    key: str
    value: str
    source: str
    revision: int
    # A legacy titled fact may still be in memory_facts.
    titled_table: bool


# Command recognition only opens the manual path. It never deletes any data.
_DELETE = r"(?:忘记|忘掉|删除|删掉|清除|移除)"
_TARGET = r"(?:关于我|我(?:的|说过的|提过的)|这条|那条|之前的|以前的|《[^》]{1,128}》|记忆|记录)[^，,。；;？?!！\n]*"
_REQUEST = re.compile(
    rf"(?:请你?|麻烦你|帮我|请帮我|能不能帮我)?(?:{_DELETE}{_TARGET}"
    rf"|把{_TARGET}(?:从(?:你的)?(?:记忆|记录)[里中])?{_DELETE})(?:吧|了)?[。!！]?"
)


def request(text: str) -> bool:
    s = text.strip()
    if s == "/forget":
        return True
    return bool(_REQUEST.fullmatch(s) and not re.search(r"提醒|待办|日程|闹钟|聊天记录|附件", s))


def _records(db: sqlite3.Connection, user: str) -> list[Fact]:
    from .memory import _title_owner
    version = name_control.revision(db, user)
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    protected = set()
    if "companion_tasks" in tables:
        protected = {row[0] for row in db.execute("SELECT key FROM companion_tasks WHERE user_id=?", (user,))}
    result = []
    for table in ("memory_facts", "memory_title_facts"):
        if table not in tables:
            continue
        named = table == "memory_title_facts"
        title = "title" if named else "''"
        query = f"SELECT key,value,source_turn_id,{title} FROM {table} WHERE user_id=?"
        for key, value, source, owner in db.execute(query, (user,)):
            if key == "preferred_name" or key.startswith("upcoming_task_") or key in protected:
                continue
            result.append(Fact(user, owner if named else _title_owner(key,value), key, value, source, version, named))
    return sorted(result, key=lambda row: (row.title, row.key, row.source))


def listed(path: Path, user: str) -> list[Fact]:
    if not user.strip():
        raise DataConflict("用户为空。")
    if not path.exists():
        return []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)) as db:
        db.execute("BEGIN")
        return _records(db, user)


def validate(seen: Fact, replacement: str) -> str:
    from .memory import _title_owner, mentioned_titles
    value = replacement.strip()
    if (not 1 <= len(value) <= 512 or value == seen.value or len(value.splitlines()) != 1
            or any(unicodedata.category(c).startswith("C") for c in replacement)):
        raise ValueError("请填写一行不同的新内容，限 1 至 512 个字。")
    if (_title_owner(seen.key, value) != seen.title
            or (seen.title and mentioned_titles(value) != [seen.title])):
        raise ValueError("更正不能改变所属项目。请保留相同的标题及完整属性。")
    return value


def apply(path: Path, user: str, seen: Fact, replacement: str | None) -> None:
    """A stale preview, a retired task or another user's row cannot authorize an edit."""
    if not user.strip() or user != seen.user or not path.exists():
        raise DataConflict("用户或记录已变化。")
    value = validate(seen, replacement) if replacement is not None else None
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True,
                                 timeout=2, isolation_level=None)) as db, db:
        db.execute("PRAGMA secure_delete=ON")
        db.execute("BEGIN IMMEDIATE")
        if seen not in _records(db, user):
            raise DataConflict("记录已变化，请重新查看。")
        table = "memory_title_facts" if seen.titled_table else "memory_facts"
        where = "user_id=? AND key=?"
        args = (user, seen.key)
        if seen.titled_table:
            where += " AND title=?"
            args += (seen.title,)
        if value is None:
            change = db.execute(f"DELETE FROM {table} WHERE {where}", args)
            expected = None
        else:
            source = "manual-" + uuid4().hex
            change = db.execute(f"UPDATE {table} SET value=?,source_turn_id=? WHERE {where}", (value, source, *args))
            expected = (value, source)
        version = name_control.invalidate_history(db, user)
        saved = db.execute(f"SELECT value,source_turn_id FROM {table} WHERE {where}", args).fetchone()
        if change.rowcount != 1 or version != seen.revision + 1 or saved != expected:
            raise DataConflict("未能确认本次操作。")
