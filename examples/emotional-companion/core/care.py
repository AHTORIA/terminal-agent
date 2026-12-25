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


def _due_date(token: str, today: date) -> date | None:
    if token in ("今天", "明天", "后天"):
        return today + timedelta(days=("今天", "明天", "后天").index(token))
    try:
        return date.fromisoformat(token)
    except ValueError:
        return None


def upcoming_tasks(text: str, turn: str, today: date, proposed: list[str]) -> list[CareTask]:
    found = []
    for clause in re.findall(r"[^，,。！？!?；;\n]+[？?]?", text):
        day = _DAY.search(clause)
        activity = _ACTIVITY.search(clause)
        candidate = any(q.strip() and q in clause for q in proposed)
        if not day or not (activity or candidate) or _NON_ASSERTION.search(clause):
            continue
        if _retirement(clause, today):
            continue  # A dated completion must not schedule a second check-in.
        if not re.match(r"^\s*(?:我|这周|提醒一下|记一下|今天|明天|后天|\d{4})", clause):
            continue
        token = day[0]
        due = _due_date(token, today)
        if due is None or due < today:
            continue
        quote = clause.strip()
        subject = quote.replace(token, "").removeprefix("我").strip()
        identity = hashlib.sha256((due.isoformat() + subject).encode()).hexdigest()[:16]
        found.append(CareTask(key="upcoming_task_" + identity, quote=quote, source_turn_id=turn, due_on=due.isoformat()))
    return found


_STOP_TOPIC = r"(?:以后|今后)?(?:请你?)?(?:别|不要)再提"


def _retirement(text: str, today: date) -> tuple[str, str | None] | None:
    """Only an explicit, unambiguous change can invalidate a stored plan."""
    text = text.strip()
    if re.match(_STOP_TOPIC, text):
        # “别再提面试了，可以吗？” asks us to stop. A question about
        # cancellation (“面试取消了，是真的吗？”) must not change the plan.
        text = re.split(r"[。！!；;\n]", text, maxsplit=1)[0].strip()
        text = re.sub(r"(?:[，,]\s*)?(?:好|行|可以)吗[？?]?$", "", text)
    if re.search(r"[？?]|如果|假如|听说|可能|是否|恢复|照常", text):
        return None
    # A direct update may be followed by feelings or a change of topic.
    # Do not bind a task in one clause to a cancellation in another.
    text = re.split(r"[，,。！!；;\n]", text, maxsplit=1)[0].strip()
    if re.search(r"没|未|不想|不用|不要取消", text):
        return None
    days = _DAY.findall(text)
    if len(days) > 1:
        return None
    due = None
    if days:
        day = _due_date(days[0], today)
        if day is None:
            return None
        due = day.isoformat()
        text = text.replace(days[0], "")
    change = re.fullmatch(r"(.+?)(?:已经?|被|临时|正式)*(?:取消|结束)了?", text)
    if not change:
        change = re.fullmatch(rf"(?:{_STOP_TOPIC}|我?(?:已经?)?取消了?)(.+?)了?", text)
    if not change:
        done = re.fullmatch(r"我?(?:已经?|刚刚?)?(面试|考)完(?:(.{0,20})了)?", text)
        if done:
            return done[1] + (done[2] or ""), due
        return None
    subject = re.sub(r"^我?的?(?:这|那)?(?:场|次)?", "", change[1]).strip()
    if not re.search(r"考|面试|答辩|比赛|汇报|演出|开会|作业", subject):
        return None
    return subject, due


def retire_task(db: sqlite3.Connection, state: AgentState, today: date | None = None) -> None:
    """A task can be cancelled even after the one-time check-in was delivered."""
    today = today or date.today()
    change = _retirement(state.user_input, today)
    if not change:
        return
    subject, due = change
    rows = db.execute("""SELECT t.key,f.value FROM companion_tasks t JOIN memory_facts f USING(user_id,key)
                         WHERE t.user_id=? AND t.cancelled=0 AND t.due_on>=?
                         AND (? IS NULL OR t.due_on=?)""", (state.user_id, today.isoformat(), due, due))
    matches = [(key, value) for key, value in rows if subject in value or (subject == "考试" and "考" in value)]
    if len(matches) == 1:
        db.execute("UPDATE companion_tasks SET cancelled=1 WHERE user_id=? AND key=?",
                   (state.user_id, matches[0][0]))


def pending_care(path: Path, state: AgentState, today: date) -> CareTask | None:
    with closing(sqlite3.connect(path)) as db:
        row = db.execute(
            """SELECT t.key,f.value,f.source_turn_id,t.due_on FROM companion_tasks t
               JOIN memory_facts f ON f.user_id=t.user_id AND f.key=t.key
               WHERE t.user_id=? AND t.cancelled=0 AND f.source_turn_id<>? AND t.due_on BETWEEN ? AND ?
               AND (t.delivered_turn IS NULL OR t.delivered_turn=?) ORDER BY t.due_on,t.key LIMIT 1""",
            (state.user_id, state.turn_id, today.isoformat(), (today+timedelta(days=1)).isoformat(), state.turn_id),
        ).fetchone()
    if row and not _PAUSE.search(state.user_input):
        return CareTask(key=row[0], quote=row[1], source_turn_id=row[2], due_on=row[3])
    return None


def delivered_care(path: Path, state: AgentState) -> None:
    task = state.care_task
    if task is None:
        return
    with closing(sqlite3.connect(path)) as db, db:
        updated = db.execute("""UPDATE companion_tasks SET delivered_turn=? WHERE user_id=? AND key=?
                                AND cancelled=0 AND (delivered_turn IS NULL OR delivered_turn=?)""",
                             (state.turn_id, state.user_id, task.key, state.turn_id))
        if updated.rowcount != 1:
            raise DataConflict("这个待办已在另一轮关怀过")
