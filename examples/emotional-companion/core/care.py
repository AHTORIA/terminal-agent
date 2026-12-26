"""Dated, user-asserted tasks can prompt one later in-conversation check-in."""
import hashlib
import re
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

from .schema import AgentState, CareTask, DataConflict

_DAY = re.compile(r"今天|明天|后天|\d{4}-\d{2}-\d{2}")
_ACTIVITY = re.compile(r"考(?:试|[一-龥A-Za-z]{1,16})|面试|答辩|比赛|汇报|演出|开会|交作业")
_NON_ASSERTION = re.compile(r"他|她|听说|如果|假如|不考|不去|取消|别记|不记|不要记|据说|是否|可能|[吗？?]")
_PAUSE = re.compile(r"先别|别提|不想聊|不要|别问|只回|只说|只回复|取消|考完|结束|不用关心")


def upcoming_tasks(text: str, turn: str, today: date, proposed: list[str]) -> list[CareTask]:
    found = []
    for clause in re.findall(r"[^，,。！？!?；;\n]+[？?]?", text):
        day = _DAY.search(clause)
        activity = _ACTIVITY.search(clause)
        candidate = any(q.strip() and q in clause for q in proposed)
        if not day or not (activity or candidate) or _NON_ASSERTION.search(clause):
            continue
        if not re.match(r"^\s*(?:我|这周|提醒一下|记一下|今天|明天|后天|\d{4})", clause):
            continue
        token = day[0]
        if token in ("今天", "明天", "后天"):
            due = today + timedelta(days=("今天", "明天", "后天").index(token))
        else:
            try:
                due = date.fromisoformat(token)
            except ValueError:
                continue
        if due < today:
            continue
        quote = clause.strip()
        found.append(CareTask(key=_task_key(quote, token, due), quote=quote,
                              source_turn_id=turn, due_on=due.isoformat()))
    return found


def retire_task(db: sqlite3.Connection, state: AgentState) -> None:
    """An explicit cancellation/completion silences the matching future check-in."""
    if not re.search(r"取消|考完|面试完|已经结束|不要再提|别再提", state.user_input):
        return
    rows = db.execute("""SELECT t.key,f.value FROM companion_tasks t JOIN memory_facts f USING(user_id,key)
                         WHERE t.user_id=? AND t.delivered_turn IS NULL AND t.cancelled=0""", (state.user_id,)).fetchall()
    matches = [(key, value) for key, value in rows if any(
        word in value and word in state.user_input for word in ("考", "面试", "答辩", "比赛", "汇报", "演出", "开会", "作业")
    )]
    if len(matches) == 1:
        db.execute("UPDATE companion_tasks SET cancelled=1 WHERE user_id=? AND key=?",
                   (state.user_id, matches[0][0]))


def pending_care(path: Path, state: AgentState, today: date) -> CareTask | None:
    if _PAUSE.search(state.user_input):
        return None
    with closing(sqlite3.connect(path)) as db:
        rows = db.execute(
            """SELECT t.key,f.value,f.source_turn_id,t.due_on FROM companion_tasks t
               JOIN memory_facts f ON f.user_id=t.user_id AND f.key=t.key
               WHERE t.user_id=? AND t.cancelled=0 AND f.source_turn_id<>? AND t.due_on BETWEEN ? AND ?
               AND (t.delivered_turn IS NULL OR t.delivered_turn=?) ORDER BY t.due_on,t.key""",
            (state.user_id, state.turn_id, today.isoformat(), (today+timedelta(days=1)).isoformat(), state.turn_id),
        )
        for key, quote, source, due in rows:
            try:
                calendar_value(key, quote, due, today)
            except DataConflict:
                # Don't announce or consume an ambiguous task. Another one may be valid.
                continue
            return CareTask(key=key, quote=quote, source_turn_id=source, due_on=due)
    return None


def delivered_care(path: Path, state: AgentState) -> None:
    task = state.care_task
    if task is None:
        return
    with closing(sqlite3.connect(path)) as db, db:
        updated = db.execute("""UPDATE companion_tasks SET delivered_turn=? WHERE user_id=? AND key=?
                                AND due_on=? AND cancelled=0 AND (delivered_turn IS NULL OR delivered_turn=?)""",
                             (state.turn_id, state.user_id, task.key, task.due_on, state.turn_id))
        if updated.rowcount != 1:
            raise DataConflict("这个待办已在另一轮关怀过")


def _task_key(quote: str, token: str, due: date) -> str:
    subject = quote.replace(token, "").removeprefix("我").strip()
    return "upcoming_task_" + hashlib.sha256((due.isoformat() + subject).encode()).hexdigest()[:16]


def calendar_value(key: str, quote: str, due_on: str, today: date) -> str:
    """Resolve a single relative day against the date used to create the task."""
    days = _DAY.findall(quote)
    relative = ("今天", "明天", "后天")
    try:
        due = date.fromisoformat(due_on)
    except ValueError as exc:
        raise DataConflict("待办日期无效") from exc
    if len(days) != 1 or key != _task_key(quote, days[0], due):
        raise DataConflict("待办原文和日期无法唯一对应")
    token = days[0]
    if token not in relative:
        if token != due_on:
            raise DataConflict("待办日期与原文不一致")
        return quote
    if (due - today).days == relative.index(token):
        return quote
    # Frame it as the recorded plan, not as an event known to have taken place.
    return f"你当时说「{quote}」，原定日期是 {due.isoformat()}。"
