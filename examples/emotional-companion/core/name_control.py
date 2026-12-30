"""User-initiated corrections to the active form of address, without a model."""
from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from .schema import ChatMessage, DataConflict, TurnInput


@dataclass(frozen=True)
class Name:
    user: str
    value: str | None = None
    source: str | None = None
    revision: int = 0


def _exists(db: sqlite3.Connection, table: str) -> bool:
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone() is not None


def revision(db: sqlite3.Connection, user: str) -> int:
    if not _exists(db, "name_controls"):
        return 0
    row = db.execute("SELECT revision FROM name_controls WHERE user_id=?", (user,)).fetchone()
    return row[0] if row else 0


def snapshot(db: sqlite3.Connection, user: str) -> Name:
    row = None
    if _exists(db, "memory_facts"):
        row = db.execute("SELECT value,source_turn_id FROM memory_facts "
                         "WHERE user_id=? AND key='preferred_name'", (user,)).fetchone()
    return Name(user, *(row or (None, None)), revision(db, user))


def read(path: Path, user: str, *, turn: str | None = None) -> Name:
    """Never create a database while inspecting a blank session."""
    if not user.strip():
        raise ValueError("缺少当前用户。")
    if not path.exists():
        return Name(user)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)) as db:
        db.execute("BEGIN")
        name = snapshot(db, user)
        if turn and name.revision and _exists(db, "memory_turns") and db.execute(
            "SELECT 1 FROM memory_turns WHERE user_id=? AND turn_id=? AND length(input_hash)=0",
            (user, turn),
        ).fetchone():
            raise DataConflict("这轮对话已失效，请重新输入。")
        return name


def validate(text: str) -> str:
    value = text.strip()
    if (not 1 <= len(value) <= 48 or not any(c.isalnum() for c in value)
            or any(not (c.isalnum() or c in " -'’·." or unicodedata.category(c).startswith("M"))
                   for c in value)):
        raise ValueError("请只填写称呼本身，限 1 至 48 个字符，不含换行或指令。")
    return value


_EMPTY_TURN = b'{"extracted_memories":[],"retrieved_memories":[]}'


def _advance(db: sqlite3.Connection, user: str) -> int:
    if not db.in_transaction:
        raise RuntimeError("称呼变更需要同一写入事务。")
    db.execute("CREATE TABLE IF NOT EXISTS name_controls(user_id TEXT PRIMARY KEY, revision INTEGER NOT NULL)")
    db.execute("INSERT INTO name_controls VALUES(?,1) ON CONFLICT(user_id) "
               "DO UPDATE SET revision=revision+1", (user,))
    return revision(db, user)


def invalidate_history(db: sqlite3.Connection, user: str) -> int:
    """A manual edit closes this user's prior histories and all stored retries."""
    version = _advance(db, user)
    if _exists(db, "memory_turns"):
        db.execute("UPDATE memory_turns SET input_hash=x'',result=? WHERE user_id=? AND length(input_hash)>0",
                   (_EMPTY_TURN, user))
        if db.execute("SELECT 1 FROM memory_turns WHERE user_id=? AND length(input_hash)>0", (user,)).fetchone():
            raise DataConflict("无法停用旧重试。")
    return version


@dataclass(frozen=True)
class Retirement:
    version: int
    turns: frozenset[str]
    old_values: tuple[str, ...]

    def remaining(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        # A quoted fragment may not contain the full old value. Discard the whole
        # pair that produced or used it, and check for literal copies elsewhere.
        kept = []
        keys = tuple(unicodedata.normalize("NFKC", v).casefold() for v in self.old_values if v)
        for user, reply in zip(messages[::2], messages[1::2]):
            if user.role != "user" or reply.role != "assistant":
                continue
            # Restored replies may contain a short form or paraphrase of the old fact.
            # Their fresh pair IDs cannot be traced to any receipt in this database.
            # Never promote such a pair into a new revision, even on the still-open tab.
            if user.from_handoff or reply.from_handoff:
                continue
            if user.memory_id in self.turns or reply.memory_id in self.turns:
                continue
            if any(k in unicodedata.normalize("NFKC", m.content).casefold() for k in keys for m in (user, reply)):
                continue
            kept.extend((user, reply))
        return kept


def retire(db: sqlite3.Connection, previous: Name, changed: set[tuple[str, str]], *,
           name: bool, retire_lookups: bool = False) -> Retirement:
    """Invalidate receipts referencing the superseded value, including earlier copies."""
    from .memory import read_update

    def affected(item) -> bool:
        return (name and item.key == "preferred_name") or (item.key, item.value) in changed

    current = _advance(db, previous.user)
    # Legacy JSON values are UTF-8 blobs. Filter keys inside this user's rows
    # before parsing. Title-specific records include the title in their value.
    keys = {key for key, _ in changed}
    if name:
        keys.add("preferred_name")
    matches = " OR ".join("instr(CAST(result AS TEXT),?)>0" for _ in keys)
    params = [json.dumps(key, ensure_ascii=False) for key in keys]
    rows = db.execute("SELECT turn_id,result FROM memory_turns WHERE user_id=? AND length(input_hash)>0 "
                      f"AND ({matches})", (previous.user, *params))
    updates = []
    affected_turns = set()
    for turn, data in rows:
        facts = read_update(data)
        wrote = any(affected(m) for m in facts["extracted_memories"])
        reads = facts["retrieved_memories"]
        if not wrote and not any(affected(m) for m in reads):
            continue
        affected_turns.add(turn)
        # Keep low-level audit lookups by default. Chat elects to invalidate the
        # whole matching turn before any planner can retry a superseded query.
        if wrote or retire_lookups or (name and any(m.key == "preferred_name" for m in reads)):
            updates.append((b"", _EMPTY_TURN, previous.user, turn))
    if updates:
        changed_rows = db.executemany("UPDATE memory_turns SET input_hash=?,result=? WHERE user_id=? AND turn_id=?",
                                      updates)
        if changed_rows.rowcount != len(updates):
            raise DataConflict("无法停用旧回执。")
    values = [value for _, value in changed]
    if name and previous.value:
        values.append(previous.value)
    return Retirement(current, frozenset(affected_turns), tuple(values))


@dataclass
class Observation:
    """One entry-point request. Only the planner reads the pre-call snapshot."""
    turn: TurnInput
    before: Name | None = None
    retired: Retirement | None = None
    retire_lookups: bool = False

    def bind(self, name: Name) -> None:
        if name.user != self.turn.user_id or self.turn.history_version not in (None, name.revision):
            raise DataConflict("称呼已更新，旧请求已失效。")
        self.before = name
        self.turn.history_version = name.revision
        self.turn.chat_history = [m for m in self.turn.chat_history if m.name_version == name.revision]

    def finish(self, path: Path) -> str:
        if self.before is None:
            return ""
        return _finish(path, self.turn, self.before, self.retired)


def _finish(path: Path, turn: TurnInput, before: Name, retired: Retirement | None) -> str:
    """Keep unrelated complete pairs. A gap or unknown ownership fails closed."""
    after = read(path, turn.user_id)
    if before == after:
        return ""
    if retired and retired.version == after.revision == before.revision + 1:
        # Only our own committed transition can transfer untainted pairs.
        for message in retired.remaining(turn.chat_history):
            message.name_version = after.revision
        if (before.value, before.source) == (after.value, after.source):
            return "已更新个人记忆。"
    elif (before.value, before.source) == (after.value, after.source):
        return "个人记忆已变化，请重新核对。"
    if after.source == turn.turn_id:
        return "称呼已更新。"
    if after.value is None:
        return "当前已没有保存的称呼。"
    return "称呼记录已变化，请重新核对。"


def change(path: Path, user: str, seen: Name, replacement: str | None) -> Name:
    """Compare what was displayed and commit the change and replay barrier together."""
    if seen.user != user or not user.strip():
        raise DataConflict("用户已变更。")
    value = validate(replacement) if replacement is not None else None
    if seen.value == value:
        raise ValueError("称呼没有变化。" if value else "还没有保存称呼。")
    if not path.exists() and seen.value is not None:
        raise DataConflict("记录已改变。")
    # Ordinary graph initialization owns the schema. No separate personal store.
    from .memory import ensure_schema
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=2, isolation_level=None)) as db, db:
        db.execute("PRAGMA secure_delete=ON")
        ensure_schema(db)
        db.execute("BEGIN IMMEDIATE")
        if snapshot(db, user) != seen:
            raise DataConflict("记录已改变。")
        invalidate_history(db, user)
        source = None
        if value is None:
            db.execute("DELETE FROM memory_facts WHERE user_id=? AND key='preferred_name'", (user,))
        else:
            source = "manual-" + uuid4().hex
            db.execute("INSERT INTO memory_facts(user_id,key,value,source_turn_id) "
                       "VALUES(?,'preferred_name',?,?) ON CONFLICT(user_id,key) "
                       "DO UPDATE SET value=excluded.value, source_turn_id=excluded.source_turn_id",
                       (user, value, source))
        saved = snapshot(db, user)
        if saved != Name(user, value, source, seen.revision + 1):
            raise DataConflict("无法核对更改。")
    return saved


ASK_NAME = "我还没有保存你的称呼。你希望我怎么称呼你？"


# Narrow, read-only request. Only self-address and an optional formatting instruction
# may be present. Quoted speech, third parties and compound tasks stay with the graph.
_QUESTION = re.compile(
    r"(?:我|你|还|记得|希望|请|让|想让|要|该|应该|平时|现在|以前|之前|原来|当时|上次|曾经|是|的|都)*"
    r"(?:怎么|怎样|如何)(?:称呼|叫|喊)我(?:的|来着)?(?:吗|呀|呢)?"
    r"(?:[?？。!！,，]\s*(?:请)?(?:只|仅)(?:需|需要)?(?:说|回|回答|回复)(?:出)?"
    r"(?:那个|这个|我的)?(?:称呼|昵称|名字|答案)(?:就好|即可)?)?[?？。!！]?"
)


def direct_question(text: str) -> bool:
    return bool(_QUESTION.fullmatch(text.strip()))
