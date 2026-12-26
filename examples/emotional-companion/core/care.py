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
_CATEGORIES = {"考试", "面试", "比赛", "答辩", "演出", "汇报", "开会"}


def _retirement(text: str, today: date) -> tuple[str, str | None] | None:
    """Only an explicit, unambiguous change can invalidate a stored plan."""
    # A question about the update isn't confirmation. A separate request for
    # support (“面试取消了，我该怎么办？”) does not undo a clear statement.
    parts = re.split(r"[，,。！!；;\n]", text.strip(), maxsplit=1)
    text = parts[0].strip()
    if re.match(_STOP_TOPIC, text):
        text = re.sub(r"(?:好|行|可以)吗[？?]?$", "", text)
    elif len(parts) > 1:
        follow = parts[1].strip()
        # A reversal about the same event (or an unclear subject) is a veto.
        # A separately named event may still go ahead.
        for part in re.split(r"[，,。！!；;\n]", follow):
            reversal = re.search(r"恢复(?:了|正常|原定|$)|照常(?:进行|举办|$)|没(?:有)?取消", part)
            if reversal:
                other = _activity_name(part[:reversal.start()])
                if other not in _CATEGORIES or other in text.replace("会议", "开会"):
                    return None
        # Resolve the immediate qualification only. Alternatives or expressions
        # of doubt leave the original event intact.
        qualifier = re.split(r"[，,。！!；;\n]", follow, maxsplit=1)[0]
        if (re.fullmatch(r"不|不对|说错了", qualifier)
                or re.search(r"不(?:太|能)?确定|真假|真的假|真的还是|听错|是不是", qualifier)
                or re.fullmatch(r"(?:这|是)?(?:确定|真的|属实|对|是)(?:吗|么|吧)?[？?]?", qualifier)):
            return None
        if re.search(r"[？?]", qualifier) and (
                re.search(r"确定|确认|属实", qualifier)
                or not (re.match(r"我|你|请|能|可以", qualifier) or re.search(r"怎么|如何", qualifier))):
            return None
    if re.search(r"[？?]|如果|假如|听说|可能|是否|恢复|照常|没|未|不想|不用|不要取消", text):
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
        done = re.fullmatch(r"我?(?:已经?|刚刚?)?(面试|考)完(?:(.*?)了)?", text)
        if done:
            return done[1] + (done[2] or ""), due
        return None
    subject = change[1].strip()
    return (subject, due) if subject else None


def _activity_name(text: str) -> str:
    """Remove scheduling syntax from both sides. Keep the actual activity and owner."""
    value = re.sub(r"\s+", "", text)
    # A date can also be the predicate (“我的面试安排在明天”).
    value = re.sub(rf"(?:安排在|定在|定于|在|是)(?:{_DAY.pattern})$", "", value)
    value = _DAY.sub("", value)
    value = re.sub(r"^(?:我)?的?(?:这|那)?(?:场|次)?", "", value)
    value = re.sub(r"^(?:早上|上午|下午|中午|晚上)?(?:\d{1,2}[:：]\d{2}|[零一二三四五六七八九十两\d]+点半?)?的?", "", value)
    value = re.sub(r"^(?:要|将|去|参加|有(?:一)?(?:场|次|个)?)+", "", value).removesuffix("的计划")
    # An exam can be stated in verb-object or noun form.
    if value in ("考", "考试"):
        return "考试"
    if re.match(r"考(?!试|虑|察|勤|核|完).+", value):
        return value[1:] + "考试"
    return "开会" if value in ("会", "会议") else value


def _same_activity(wanted: str, quote: str) -> bool:
    activity = _activity_name(quote)
    if activity == wanted:
        return True
    # A generic category can identify a unique qualified event. An activity
    # mentioned only inside another task (e.g. 准备面试材料) cannot.
    return (wanted in _CATEGORIES and activity.endswith(wanted)
            and not activity.startswith(("陪", "带", "帮", "给", "看")))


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
    wanted = _activity_name(subject)
    if not wanted:
        return
    matches = [(key, value) for key, value in rows if _same_activity(wanted, value)]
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
