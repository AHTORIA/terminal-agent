"""Repair old calendar metadata without reinterpreting removed sources.

Run in the caller's immediate transaction before returning cached observations.
Do not read a different account to repair this one. Preserve each quarantined
quote in the owner's management view for source-level deletion only.
"""
from __future__ import annotations

import json

from .management import _invalidate, _tables, ensure_controls
from .time_scope import planned, valid


def _invalid(column: str, allow_month: bool = False) -> str:
    # Do not pass relative strings such as SQLite's 'now' to an index
    # expression. The empty string is a legacy unknown, not a malformed date.
    month = "[0-9][0-9][0-9][0-9]-[0-9][0-9]"
    day = month + "-[0-9][0-9]"
    partial = (f"WHEN {column} GLOB '{month}' THEN "
               f"{column}||'-01' IS NOT date({column}||'-01','+0 days')" if allow_month else "")
    return f"""CASE WHEN {column}='' THEN 0 WHEN {column} GLOB '0000-*' THEN 1
        {partial} WHEN {column} GLOB '{day}' THEN {column} IS NOT date({column},'+0 days')
        ELSE 1 END"""


_MALFORMED = f"({_invalid('event_on', True)} OR {_invalid('recorded_on')})"
_FORECAST = "kind IN ('fact','emotion') AND recorded_on<>'' AND event_on>recorded_on"
_MISFILED = f"status='current' AND {_FORECAST}"


def _restore(db, user, key, owner, names):
    """Recover a verified current slot displaced by a bad date or future plan."""
    if key in {"preferred_name", "nickname", "user_name", "preferred_nickname", "reply_length"}:
        return
    if "memory_turns" not in names or db.execute(
            "SELECT 1 FROM companion_controls WHERE user_id=? AND revision<>''", (user,)).fetchone():
        return
    if "retired_turns" in names and db.execute(
            "SELECT 1 FROM retired_turns WHERE user_id=? LIMIT 1", (user,)).fetchone():
        return
    candidates = db.execute(f"""SELECT id,value,source_turn_id,event_on,recorded_on,status,kind
        FROM memory_events WHERE user_id=? AND key=? AND owner=? AND status IN ('current','history')
        AND NOT ({_FORECAST})
        ORDER BY event_on DESC,id DESC LIMIT 2""", (user, key, owner)).fetchall()
    if not candidates:
        return
    serial, quote, source, day, disclosed, status, kind = candidates[0]
    if (status != "history" or kind != "fact" or not valid(day, month=False)
            or not valid(disclosed, month=False)
            or len(candidates) > 1 and day.startswith(candidates[1][3])):
        return
    # No inference from a missing current alone. Require a surviving write
    # receipt for the exact source and no other active projection.
    receipt = db.execute("SELECT result FROM memory_turns WHERE user_id=? AND turn_id=?",
                         (user, source)).fetchone()
    if not receipt:
        return
    expected = {"key": key, "value": quote, "source_turn_id": source, "event_on": day,
                "recorded_on": disclosed, "kind": kind}
    try:
        writes = json.loads(receipt[0])["extracted_memories"]
        if not any(isinstance(item, dict) and all(item.get(k) == v for k, v in expected.items())
                   for item in writes):
            return
    except (KeyError, TypeError, ValueError):
        return
    if ("memory_title_facts" if owner else "memory_facts") not in names:
        return
    if owner:
        done = db.execute("INSERT OR IGNORE INTO memory_title_facts VALUES(?,?,?,?,?)",
                          (user, owner, key, quote, source))
    else:
        done = db.execute("INSERT OR IGNORE INTO memory_facts VALUES(?,?,?,?)",
                          (user, key, quote, source))
    if done.rowcount:
        db.execute("UPDATE memory_events SET status='current' WHERE user_id=? AND id=?", (user, serial))


def _affected(db, user, names):
    tasks = "companion_tasks" in names
    join = ("LEFT JOIN companion_tasks t ON e.kind='task' AND t.user_id=e.user_id AND t.key=e.key"
            if tasks else "")
    due = "t.due_on" if tasks else "NULL"
    select = f"""SELECT e.id,e.key,e.owner,e.value,e.source_turn_id,e.recorded_on,e.kind,e.status,{due},e.event_on
        FROM memory_events e {join} WHERE e.user_id=? AND e.status IN ('current','history')"""
    rows = db.execute(f"{select} AND {_MALFORMED}", (user,)).fetchall()
    rows.extend(db.execute(f"{select} AND {_MISFILED} AND NOT {_MALFORMED}", (user,)).fetchall())
    if tasks:
        rows.extend(db.execute(f"""{select} AND e.kind='task' AND e.event_on<>t.due_on
                                  AND NOT {_MALFORMED}""", (user,)).fetchall())
    return rows


def repair(db, user: str) -> str | None:
    """Return the new revision only if any unusable dates or old task bindings changed."""
    names = _tables(db)
    if "memory_events" not in names:
        return None
    # Install partial indices once. Ordinary reservations should not
    # pay a scan of all past statements merely to check migration state.
    if "calendar_malformed" not in names:
        db.execute(f"CREATE INDEX calendar_malformed ON memory_events(user_id) WHERE {_MALFORMED}")
    if "calendar_task" not in names:
        db.execute("CREATE INDEX calendar_task ON memory_events(user_id,key) WHERE kind='task'")
    if "calendar_plan" not in names:
        db.execute(f"CREATE INDEX calendar_plan ON memory_events(user_id) WHERE {_MISFILED}")
    rows = _affected(db, user, names)
    if not rows:
        return None
    ensure_controls(db)
    db.execute("PRAGMA secure_delete=ON")
    displaced = []
    for serial, key, owner, value, source, recorded, kind, status, due_on, event in rows:
        if due_on and valid(due_on, month=False) and (not recorded or valid(recorded, month=False)):
            db.execute("UPDATE memory_events SET event_on=? WHERE user_id=? AND id=?", (due_on, user, serial))
            continue
        if valid(event) and valid(recorded, month=False) and planned(kind, event, recorded):
            db.execute("UPDATE memory_events SET status='history' WHERE user_id=? AND id=?", (user, serial))
        else:
            db.execute("""UPDATE memory_events SET event_on='',recorded_on=?,status='invalid_date'
                       WHERE user_id=? AND id=?""",
                       (recorded if valid(recorded, month=False) else "", user, serial))
            if "memory_topics" in names:
                db.execute("DELETE FROM memory_topics WHERE user_id=? AND event_id=?", (user, serial))
        # Remove even a misfiled legacy title or stale alias, but never
        # remove a valid fact from a different source with the same key.
        removed = 0
        for table in ("memory_facts", "memory_title_facts"):
            if table in names:
                removed += db.execute(f"""DELETE FROM {table} WHERE user_id=? AND key=?
                    AND value=? AND source_turn_id=?""", (user, key, value, source)).rowcount
        if removed == 1 and status == "current" and kind == "fact":
            displaced.append((key, owner))
    for key, owner in displaced:
        _restore(db, user, key, owner, names)
    _invalidate(db, user, names)
    return db.execute("SELECT revision FROM companion_controls WHERE user_id=?", (user,)).fetchone()[0]
