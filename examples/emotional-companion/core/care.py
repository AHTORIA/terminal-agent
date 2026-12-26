"""Dated, user-asserted tasks can prompt one later in-conversation check-in."""
import hashlib
import re
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

from .schema import AgentState, CareTask, DataConflict

_DAY = re.compile(r"今天|明天|后天|\d{4}-\d{2}-\d{2}")
_QUOTED = re.compile(r"""“[^”]*”|「[^」]*」|『[^』]*』|‘[^’]*’|"[^"]*"|'[^']*'""")
_ACTIVITY = re.compile(r"(?:考试|面试|答辩|比赛|汇报|演出|开会|交作业)(?!成绩|结果|材料)")
_NON_ASSERTION = re.compile(r"听说|如果|假如|取消|别记|不记|不要记|据说|是否|可能|也许|提醒我|考完|结束了|[吗？?]")
_CLOCK = re.compile(
    r"^(?:凌晨|早上|上午|中午|下午|晚上)?"
    r"(?:\d{1,2}[:：]\d{2}|[零一二三四五六七八九十两\d]+点(?:半|[零一二三四五六七八九十两\d]+分)?)?"
)
_PARTICIPATION = re.compile(r"^(?:参加|出席|和|与|跟|陪|带)")
_PREFIX = re.compile(r"^(?:这周|提醒一下|记一下)")
_MODAL = re.compile(r"^(?:就|还|又|也|将|要|会|得|打算|准备|计划|需要|去|一起)*")


def _personal_task(clause: str, day: str, proposed: bool) -> bool:
    """Use the subject's position relative to the date, not a list of relatives.

    A proposal may identify an unfamiliar activity. It is not evidence of who
    is doing it. A date-first clause needs a direct action or participation.
    """
    text = _PREFIX.sub("", re.sub(r"\s+", "", clause))
    subject, _, action = text.partition(day)
    # A coordinated date belongs to the time expression, not the subject.
    # Keep the original quote for the separate date-validity check.
    action = re.sub(rf"^(?:或(?:者)?|和)(?:{_DAY.pattern})", "", action)
    action = _CLOCK.sub("", action)
    if subject.startswith("我的") and "的" not in subject[2:]:
        return bool(_ACTIVITY.search(subject) and re.search(r"(?:是|在|定于)$", subject))
    if subject and not re.fullmatch(r"我们?(?:要|会|准备|打算|计划)?|我(?:和|与|跟).+", subject):
        return False
    if not subject and action.startswith("我"):
        action = re.sub(r"^我们?", "", action)
    verb = _MODAL.sub("", action)
    if not verb or _DAY.search(verb) or re.match(r"^(?:并)?(?:不|没|无需)", verb):
        return False
    if day == "今天" and re.match(r"^(?:刚刚?|已经?)(?:结束|完成|参加|出席)|^(?:结束|完成|参加|出席)了", verb):
        return False
    # 考 is a verb in 考高数, not in 思考 or 考虑. A spectator or a
    # discussion of results does not by itself establish a scheduled event.
    if _ACTIVITY.match(verb) or re.match(r"考(?!试|虑|察|勤|核|完).+", verb):
        return True
    activity = _ACTIVITY.search(verb)
    if activity and re.match(r"^(?:正在|在)?(?:看|讨论|关注|思考)", verb):
        return False
    if re.match(r"有|在|给", verb) or _PARTICIPATION.match(verb):
        return bool(activity or proposed)
    # A qualified event (“英语考试”) can follow an explicit first person.
    # Without that subject, the prefix could be someone else's name.
    if subject and activity and activity.end() == len(verb) and "的" not in verb:
        return True
    return proposed and bool(subject or verb != action)


_PAUSE = re.compile(r"先别|别提|不想聊|不要|别问|只回|只说|只回复|取消|考完|结束|不用关心")


def upcoming_tasks(text: str, turn: str, today: date, proposed: list[str]) -> list[CareTask]:
    found = []
    # A first-person statement inside a quotation belongs to the quoted speaker.
    # Mask it before splitting (including any commas inside), but retain the
    # original offsets for the exact evidence stored with the task.
    visible = _QUOTED.sub(lambda m: " " * len(m[0]), text)
    indirect = False
    for match in re.finditer(r"[^，,。！？!?；;\n]+[？?]?", visible):
        visible_clause = match[0].strip()
        if match.start() == 0 or visible[match.start() - 1] not in "，,":
            indirect = False
        raw = text[match.start():match.end()].strip()
        if re.match(r"如果|假如|要是|万一|倘若|假设", visible_clause) or re.search(r"(?:说过?|告诉我|写道)[：:]?$", raw):
            indirect = True
        day = _DAY.search(visible_clause)
        if not day or indirect or _NON_ASSERTION.search(visible_clause):
            continue
        start = match.start() + match[0].index(visible_clause)
        clause = text[start:start + len(visible_clause)]
        candidate = any(q.strip() and q in visible_clause for q in proposed)
        if not _personal_task(visible_clause, day[0], candidate):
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
