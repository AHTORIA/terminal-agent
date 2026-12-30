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


def _due_date(token: str, today: date) -> date | None:
    if token in ("今天", "明天", "后天"):
        return today + timedelta(days=("今天", "明天", "后天").index(token))
    try:
        return date.fromisoformat(token)
    except ValueError:
        return None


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
        if _retirement(clause, today):
            continue  # A dated completion must not schedule a second check-in.
        if not re.match(r"^\s*(?:我|这周|提醒一下|记一下|今天|明天|后天|\d{4})", clause):
            continue
        token = day[0]
        due = _due_date(token, today)
        if due is None or due < today:
            continue
        quote = clause.strip()
        found.append(CareTask(key=_task_key(quote, token, due), quote=quote,
                              source_turn_id=turn, due_on=due.isoformat()))
    return found


_ASK = r"你?(?:能不能|能否|可以)"
_STOP_TOPIC = rf"(?:但(?:是)?|不过)?(?:{_ASK})?(?:以后|今后|现在|之后)?(?:请你?)?(?:别|不要)再提"
_DEPENDENT = re.compile(
    r"(?:(?<!听我)说|问|告诉|写道|转述)(?:了|过)?[我你]?[：:]?$|(?:提醒我|不知道|不确定)[：:]?$"
    r"|举例|例子|假设|(?:^|请|帮我|替我|怎么)(?:翻译|解释|写)|(?:请|帮我|替我).*(?:翻译|解释|写)"
)
_CATEGORIES = {"考试", "面试", "比赛", "答辩", "演出", "汇报", "开会"}
_REVERSAL = re.compile(r"恢复(?:了|正常|原定|$)|照常(?:进行|举办|$)|没(?:有)?取消")


def _retirement(text: str, today: date) -> tuple[str, str | None] | None:
    """Only an explicit, unambiguous change can invalidate a stored plan."""
    # A question about the update isn't confirmation. A separate request for
    # support (“面试取消了，我该怎么办？”) does not undo a clear statement.
    parts = re.split(r"[，,。！!；;\n]", text.strip(), maxsplit=1)
    text = parts[0].strip()
    if re.match(_STOP_TOPIC, text):
        text = re.sub(r"(?:好|行|可以)吗[？?]?$", "", text)
        if re.match(_ASK, text):
            text = re.sub(r"吗?[？?]?$", "", text)
    elif len(parts) > 1:
        follow = parts[1].strip()
        # A reversal about the same event (or an unclear subject) is a veto.
        # A separately named event may still go ahead.
        if _REVERSAL.search(follow):
            for part in re.split(r"[，,。！!；;\n]", follow):
                if reversal := _REVERSAL.search(part):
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


def _changes(text: str, today: date) -> dict[tuple[str, str | None, bool], int]:
    """Find independent changes, including after another request or a greeting."""
    # A quoted speaker's punctuation must never create a new user instruction.
    visible = re.sub(r"""“[^”]*(?:”|$)|「[^」]*(?:」|$)|『[^』]*(?:』|$)|‘[^’]*(?:’|$)|"[^"]*"|'[^']*'""",
                     lambda m: "·" * len(m[0]), text)
    changes = {}
    dependent = False
    for part in re.finditer(r"[^，,。！？!?；;\n]+[？?]?", visible):
        if not part.start() or visible[part.start() - 1] not in "，,":
            dependent = False
        clause = part[0].strip()
        if dependent:
            continue
        # A reporting verb or condition governs the following comma clauses.
        # It cannot invalidate the name of the activity in the current clause.
        if not _retirement(clause, today):
            conditional = re.match(r"如果|假如|要是|万一|倘若", clause)
            dependent = bool(_DEPENDENT.search(clause) or
                             (conditional and not re.fullmatch(r"如果你?方便(?:的话)?", clause)))
            continue
        stop = bool(re.match(_STOP_TOPIC, clause))
        # Keep the original continuation for doubt, questions and reversals.
        change = _retirement(visible[part.start():], today)
        if change:
            subject, due = change
            wanted = _activity_name(subject)
            if wanted:
                changes[wanted, due, stop] = part.start()
    return changes


def retire_task(db: sqlite3.Connection, state: AgentState, today: date | None = None,
                proposed: tuple[CareTask, ...] = ()) -> set[str]:
    """Retire stored events and suppress matching writes in the same transaction."""
    today = today or date.today()
    changes = _changes(state.user_input, today)
    retired: set[str] = set()
    if not changes:
        return retired
    rows = db.execute("""SELECT t.key,f.value,t.due_on FROM companion_tasks t JOIN memory_facts f USING(user_id,key)
                         WHERE t.user_id=? AND t.cancelled=0 AND t.due_on>=?""", (state.user_id, today.isoformat()))
    candidates = {key: (value, day, -1) for key, value, day in rows}
    for task in proposed:
        candidates.setdefault(task.key, (task.quote, task.due_on, state.user_input.rfind(task.quote)))
    for (wanted, due, stop), offset in changes.items():
        # A factual cancellation needs a unique preceding event. A request to
        # stop discussing a topic covers all matching plans in the current scope.
        matches = {key for key, (quote, day, position) in candidates.items()
                   if (stop or position < offset) and (not due or day == due)
                   and _same_activity(wanted, quote)}
        if stop or len(matches) == 1:
            retired.update(matches)
    db.executemany("UPDATE companion_tasks SET cancelled=1 WHERE user_id=? AND key=?",
                   ((state.user_id, key) for key in retired))
    return retired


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
