"""Dated, user-asserted tasks can prompt one later in-conversation check-in."""
import hashlib
import re
import sqlite3
from contextlib import closing
from datetime import date, timedelta

from .schema import AgentState, CareTask, DataConflict
from .management import care_enabled, private_turn
from .storage import Database, connect

_DAY = re.compile(r"今天|明天|后天|\d{4}-\d{2}-\d{2}")
_ACTIVITY = re.compile(r"考(?:试|[一-龥A-Za-z]{1,16})|面试|答辩|比赛|汇报|演出|开会|交作业")
_NON_ASSERTION = re.compile(r"他|她|室友|朋友|同学|家人|同事|同桌|老师|同伴|同事|妈妈|爸爸|姐姐|哥哥|弟弟|妹妹|"
                            r"听说|如果|假如|不|没|无需|无须|取消|别记|据说|是否|可能|[吗？?]")
_PAUSE = re.compile(r"先别|别提|不想聊|先不聊|先放一放|不要|别问|只回|只说|只回复|取消|考完|结束|不用关心")
_RETURN_GREETING = re.compile(r"我又?回?来[了啦][。！!~～]*")
_CHECK_IN = re.compile(r"祝|顺利|加油|进展如何|感觉怎么样|还好吗|不聊|不谈|不提|不作讨论|不讨论|暂不关注|放一放")


def upcoming_tasks(text: str, turn: str, today: date, proposed: list[str]) -> list[CareTask]:
    if re.search(r"(?:不要|别|不用|不必|不需要).{0,6}(?:提|问|关心|跟进)", text):
        return []
    found = []
    for clause in re.findall(r"[^，,。！？!?；;\n]+[？?]?", text):
        day = _DAY.search(clause)
        activity = _ACTIVITY.search(clause)
        candidate = any(q.strip() and q in clause for q in proposed)
        if not day or not (activity or candidate) or _NON_ASSERTION.search(clause):
            continue
        if re.search(r"(?:我(?:的)?[\u4e00-\u9fff]{1,8})(?:要|打算)?(?:今天|明天|后天)", clause) and not re.match(
            r"我(?:在|要在|计划|打算|准备|将于|要|预计|定在|确定|决定|有个|是)(?:今天|明天|后天)", clause
        ):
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
    from .support import _direct_clauses

    direct, routines = _direct_clauses(state.user_input)
    direct.extend(c for c in routines if re.match(r"^(?:我)?(?:以后|今后)", c))
    retired = []
    for clause in direct:
        if re.search(r"吗|是否|可能|也许|听说|据说|[？?]", clause):
            continue
        change = re.search(r"取消|考完|面试完|已经结束|改到|推迟|延期", clause)
        stop = re.search(r"(?:不要|别)再(?:提(?!问|建议)|问)", clause)
        if change and not re.search(r"(?:没|未|不|并非|别|差点|考虑|打算|计划|准备).{0,6}$",
                                    clause[:change.start()]):
            retired.append(clause)
        elif stop and not re.search(r"先|暂时|今天|本次|这次|这轮|现在|这会", clause[:stop.start()]):
            retired.append(clause)
    if not retired:
        return
    rows = db.execute("""SELECT t.key,f.value FROM companion_tasks t JOIN memory_facts f USING(user_id,key)
                         WHERE t.user_id=? AND t.delivered_turn IS NULL AND t.cancelled=0""", (state.user_id,)).fetchall()
    # The activity must be named in the operative clause. A lone pending task
    # does not make "别再提住址" a cancellation of an unrelated appointment.
    matches = [(key, value) for key, value in rows if any(
        word in value and word in clause for clause in retired
        for word in ("考", "面试", "答辩", "比赛", "汇报", "演出", "开会", "作业")
    )]
    if not matches and len(rows) == 1 and any(re.search(r"这(?:个|项)待办", c) for c in retired):
        matches = rows
    if len(matches) == 1:
        db.execute("UPDATE companion_tasks SET cancelled=1 WHERE user_id=? AND key=?",
                   (state.user_id, matches[0][0]))


def _due_rows(db: sqlite3.Connection, state: AgentState, today: date) -> sqlite3.Cursor:
    return db.execute(
        """SELECT t.key,f.value,f.source_turn_id,t.due_on FROM companion_tasks t
           JOIN memory_facts f ON f.user_id=t.user_id AND f.key=t.key
           WHERE t.user_id=? AND t.cancelled=0 AND f.source_turn_id<>? AND t.due_on BETWEEN ? AND ?
           AND (t.delivered_turn IS NULL OR t.delivered_turn=?) ORDER BY t.due_on,t.key""",
        (state.user_id, state.turn_id, today.isoformat(), (today+timedelta(days=1)).isoformat(), state.turn_id),
    )


def pending_care(path: Database, state: AgentState, today: date) -> CareTask | None:
    if not care_enabled(path, state.user_id) or private_turn(state.user_input):
        return None
    scope = state.plan.care_scope if state.plan else "skip"
    open_chat = scope == "open_chat" or _RETURN_GREETING.fullmatch(state.user_input.strip()) is not None
    if re.search(r"帮我|请你|翻译|解释|怎么做|请写|别再|先不谈|换个话题|想静静|不必问", state.user_input):
        return None
    topic_keys = {memory.key for memory in state.retrieved_memories} if scope == "same_topic" else set()
    if _PAUSE.search(state.user_input) or (not open_chat and not topic_keys):
        return None
    with closing(connect(path)) as db:
        if db.execute("SELECT 1 FROM companion_care_days WHERE user_id=? AND day=? AND turn_id<>?",
                      (state.user_id, today.isoformat(), state.turn_id)).fetchone():
            return None
        for key, quote, source_turn, due_on in _due_rows(db, state, today):
            if open_chat or key in topic_keys:
                return CareTask(key=key, quote=quote, source_turn_id=source_turn, due_on=due_on)
    return None


def deferred_check_in(path: Database, state: AgentState, today: date, draft: str,
                      *, isolated: bool = False) -> str | None:
    """Identify a check-in about a due task even when the writer added it from history."""
    clauses = [part for part in re.findall(r"[^。！？!?\n]+[。！？!?]?", draft) if _CHECK_IN.search(part)]
    if not clauses:
        return None
    if isolated:
        # Even a yes/no retry decision must not be a side channel for an old appointment.
        # A generic well-wish does not establish a task. Do not introduce new activities.
        for clause in clauses:
            if any(m[0] not in state.user_input for m in _ACTIVITY.finditer(clause)):
                return clause.strip()
        return None
    with closing(connect(path)) as db:
        for _, quote, _, _ in _due_rows(db, state, today):
            subject = _DAY.sub("", quote).removeprefix("我")
            anchors = {subject}
            activity = _ACTIVITY.search(subject)
            if activity:
                anchors.add(activity[0])
                if activity[0].startswith("考"):
                    anchors.add("考试")
                    course = activity[0].removeprefix("考")
                    if len(course) >= 2:
                        anchors.add(course)
            if not _PAUSE.search(state.user_input) and any(word in state.user_input for word in anchors if word):
                continue
            for clause in clauses:
                if any(word and word in clause for word in anchors):
                    return clause.strip()
    return None


def followup(task: CareTask, today: date | None = None, *, question: bool = True) -> str:
    # A relative date inside an old quote can be misleading on the day itself.
    activity = _ACTIVITY.search(task.quote)
    if today and task.due_on == today.isoformat() and activity:
        if not question:
            return f"今天的{activity[0]}，想说的时候我在听。"
        return f"之前提到的{activity[0]}，今天想聊聊吗？不急。"
    if not question:
        return f"你说过「{task.quote}」，想聊的话我在听。"
    return f"你之前说过「{task.quote}」，现在感觉怎么样？"


def delivered_care(path: Database, state: AgentState, today: date | None = None) -> None:
    task = state.care_task
    if task is None:
        return
    with closing(connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM companion_controls WHERE user_id=? AND care=0", (state.user_id,)).fetchone():
            raise DataConflict("关怀已关闭")
        if today:
            day = today.isoformat()
            db.execute("INSERT OR IGNORE INTO companion_care_days VALUES(?,?,?,?)",
                       (state.user_id, day, task.key, state.turn_id))
            if not db.execute("SELECT 1 FROM companion_care_days WHERE user_id=? AND day=? AND key=? AND turn_id=?",
                              (state.user_id, day, task.key, state.turn_id)).fetchone():
                raise DataConflict("今天已跟进另一项待办")
        updated = db.execute("""UPDATE companion_tasks SET delivered_turn=? WHERE user_id=? AND key=?
                                AND cancelled=0 AND (delivered_turn IS NULL OR delivered_turn=?)
                                AND due_on=? AND EXISTS(SELECT 1 FROM memory_facts
                                  WHERE user_id=? AND key=? AND source_turn_id=? AND value=?)""",
                             (state.turn_id, state.user_id, task.key, state.turn_id, task.due_on,
                              state.user_id, task.key, task.source_turn_id, task.quote))
        if updated.rowcount != 1:
            raise DataConflict("这个待办已在另一轮关怀过")
