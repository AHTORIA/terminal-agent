"""Dated, user-asserted tasks can prompt one later in-conversation check-in."""
import hashlib
import re
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

from .schema import AgentState, CareTask, DataConflict

_DAY = re.compile(r"今天|明天|后天|\d{4}-\d{2}-\d{2}")
_QUOTED = re.compile(r'“[^”]*”|「[^」]*」|『[^』]*』|‘[^’]*’|"[^"]*"')
_OTHER_SUBJECT = re.compile(
    r"^(?:这周|提醒一下|记一下)?(?:上午|下午|早上|晚上)?(?:我(?:的)?)?"
    r"(?:朋友|同事|同学|室友|队友|老师|学生|同桌|闺蜜|家人|孩子|儿子|女儿|父母|父亲|母亲|"
    r"爸|妈|哥|姐|弟|妹|老公|老婆|丈夫|妻子|男友|女友|男朋友|女朋友|对象)"
)
_ACTIVITY = re.compile(r"考(?:试|[一-龥A-Za-z]{1,16})|面试|答辩|比赛|汇报|演出|开会|交作业")
_NON_ASSERTION = re.compile(r"他|她|听说|如果|假如|不考|不去|取消|别记|不记|不要记|据说|是否|可能|[吗？?]")
_PAUSE = re.compile(r"先别|别提|不想聊|不要|别问|只回|只说|只回复|取消|考完|结束|不用关心")


def upcoming_tasks(text: str, turn: str, today: date, proposed: list[str]) -> list[CareTask]:
    found = []
    # A first-person statement inside a quotation belongs to the quoted speaker.
    # Mask it before splitting (including any commas inside), but retain the
    # original offsets for the exact evidence stored with the task.
    visible = _QUOTED.sub(lambda m: " " * len(m[0]), text)
    conditional = False
    for match in re.finditer(r"[^，,。！？!?；;\n]+[？?]?", visible):
        visible_clause = match[0].strip()
        if match.start() == 0 or visible[match.start() - 1] not in "，,":
            conditional = False
        if re.match(r"如果|假如|要是|万一|倘若|假设", visible_clause):
            conditional = True
        day = _DAY.search(visible_clause)
        if not day or conditional or _OTHER_SUBJECT.match(_DAY.sub("", visible_clause, count=1).strip()):
            continue
        start = match.start() + match[0].index(visible_clause)
        clause = text[start:start + len(visible_clause)]
        activity = _ACTIVITY.search(visible_clause)
        candidate = any(q.strip() and q in visible_clause for q in proposed)
        if not (activity or candidate) or _NON_ASSERTION.search(visible_clause):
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
        subject = quote.replace(token, "").removeprefix("我").strip()
        identity = hashlib.sha256((due.isoformat() + subject).encode()).hexdigest()[:16]
        found.append(CareTask(key="upcoming_task_" + identity, quote=quote, source_turn_id=turn, due_on=due.isoformat()))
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
