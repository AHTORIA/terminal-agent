"""Dated, user-asserted tasks can prompt one later in-conversation check-in."""
import hashlib
import re
import sqlite3
from contextlib import closing
from datetime import date, timedelta

from .care_scope import DAY as _DAY, changes, due_date, hold_this_turn, topics
from .schema import AgentState, CareTask, DataConflict
from .management import _invalidate, _tables, care_enabled, protected
from .storage import Database, connect

_ACTIVITY = re.compile(r"(?<![思参])考(?!虑|验|量|察)(?:试|[一-龥A-Za-z]{1,16})|面试|答辩|比赛|汇报|演出|开会|会议|交作业")
_NON_ASSERTION = re.compile(r"他|她|室友|朋友|同学|家人|同事|同桌|老师|同伴|同事|妈妈|爸爸|姐姐|哥哥|弟弟|妹妹|"
                            r"听说|如果|假如|不|没|无需|无须|取消|别记|据说|是否|可能|改期|改到|延期|推迟|结束|恢复|考完|"
                            r"说过|转述|大后天|聊|谈论|提起|说说|问你|帮我|好奇|记得|如何|怎么|祝|结果|想到|比如|[吗？?]")
_RETURN_GREETING = re.compile(r"我又?回?来[了啦][。！!~～]*")
_CHECK_IN = re.compile(r"[？?]|祝|顺利|加油|怎么样|怎样了|还好吗|还好么|想聊聊|有结果|进展|进行得如何|准备得如何|结果如何|"
                       r"不聊|不谈|不提|不作讨论|不讨论|暂不关注|放一放")


def upcoming_tasks(text: str, turn: str, today: date, proposed: list[str]) -> list[CareTask]:
    from .support import _direct_clauses

    direct, routines = _direct_clauses(text)
    declined = set()
    if any(re.search(r"(?:不要|别|不用|不必|不需要|不想|不希望|请勿|无需).{0,8}(?:提|问|关心|关怀|跟进)", c)
           for c in direct + routines):
        declined = {op.activity for op in changes(text, today) if op.action == "mute"}
        if not declined or declined & {"全部", "待办"}:
            return []
    found = []
    for clause in direct:
        if hold_this_turn(clause) or clause not in text:
            continue
        day = _DAY.search(clause)
        activity = _ACTIVITY.search(clause)
        candidate = any(q.strip() and q in clause for q in proposed)
        if not day or not (activity or candidate) or _NON_ASSERTION.search(clause):
            continue
        if re.search(r"(?:我(?:的)?[\u4e00-\u9fff]{1,8})(?:要|打算)?(?:今天|明天|后天)", clause) and not re.match(
            r"我(?:在|要在|计划|打算|准备|将于|要|预计|定在|确定|决定|有个|是)?(?:今天|明天|后天)", clause
        ):
            continue
        if not re.match(r"^\s*(?:我|这周|提醒一下|记一下|今天|明天|后天|\d{4})", clause):
            continue
        dates = _DAY.findall(clause)
        labels = topics(clause)
        if len(labels) > 1 or labels & declined:
            continue
        if len(dates) > 1 and (len(labels) != 1 or re.search(r"或|还是|到|至", clause)
                                or not re.search(r"和|与|以及|、", clause)):
            continue
        for token in dict.fromkeys(dates):
            due = due_date(token, today)
            if due is None or due < today:
                continue
            quote = clause.strip()
            subject = quote.replace(token, "").removeprefix("我").strip()
            identity = hashlib.sha256((due.isoformat() + subject).encode()).hexdigest()[:16]
            found.append(CareTask(key="upcoming_task_" + identity, quote=quote, source_turn_id=turn,
                                  due_on=due.isoformat()))
    return found


def scope_label(activity: str, due_on: str) -> str:
    topic = "所有待办" if activity == "全部" else activity
    return "不主动关心" + (due_on + " 的" if due_on else "") + topic


def _scopes(db, user_id):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='companion_care_scopes'").fetchone():
        return set()
    return set(db.execute("SELECT activity,due_on FROM companion_care_scopes WHERE user_id=?", (user_id,)))


def _muted(scopes, quote, due):
    return bool(scopes and any((name, day) in scopes for name in topics(quote) | {"全部"} for day in ("", due)))


def is_cancelled(db: sqlite3.Connection, user_id: str, key: str, *,
                 include_withdrawn: bool = True, for_recall: bool = False) -> bool:
    """An explicit fact query can ignore opt-outs, never an event cancellation.

    When retrieving a whole quote, check all dates asserted in that quote.
    Delivery validates the selected day and renders only that date.
    """
    if not key.startswith("upcoming_task_"):
        return False
    column = "t.cancelled"
    if not include_withdrawn and any(r[1] == "withdrawn" for r in db.execute("PRAGMA table_info(companion_tasks)")):
        column = "(t.cancelled AND NOT t.withdrawn)"
    row = db.execute(f"""SELECT {column},t.due_on,f.value,f.source_turn_id FROM companion_tasks t
                         JOIN memory_facts f USING(user_id,key) WHERE t.user_id=? AND t.key=?""",
                     (user_id, key)).fetchone()
    if not row or row[0] or (include_withdrawn and _muted(_scopes(db, user_id), row[2], row[1])):
        return True
    if for_recall and len(_DAY.findall(row[2])) > 1:
        return bool(db.execute(f"""SELECT 1 FROM companion_tasks t JOIN memory_facts f USING(user_id,key)
            WHERE t.user_id=? AND f.value=? AND f.source_turn_id=? AND {column}""",
                               (user_id, row[2], row[3])).fetchone())
    return False


def sync_withdrawn(db: sqlite3.Connection, user_id: str) -> None:
    # Keep the legacy cancelled flag fail-closed, while distinguishing permission
    # from an objectively retired event. An old cancelled row is never re-enabled.
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='companion_care_scopes'").fetchone():
        return
    scopes = _scopes(db, user_id)
    if not scopes:
        db.execute("UPDATE companion_tasks SET cancelled=0,withdrawn=0 WHERE user_id=? AND withdrawn=1", (user_id,))
        return
    rows = db.execute("""SELECT t.key,t.due_on,f.value,t.withdrawn FROM companion_tasks t
                         JOIN memory_facts f USING(user_id,key) WHERE t.user_id=?
                         AND (t.cancelled=0 OR t.withdrawn=1)""", (user_id,)).fetchall()
    for key, due, quote, previous in rows:
        muted = int(_muted(scopes, quote, due))
        if muted != previous:
            db.execute("UPDATE companion_tasks SET cancelled=?,withdrawn=? WHERE user_id=? AND key=?",
                       (muted, muted, user_id, key))


def forget_scopes(db: sqlite3.Connection, user_id: str, source_turn_id: str | None = None) -> int:
    if not _scopes(db, user_id):
        return 0
    deleted = db.execute("""DELETE FROM companion_care_scopes WHERE user_id=?
                            AND (? IS NULL OR source_turn_id=?)""",
                         (user_id, source_turn_id, source_turn_id)).rowcount
    if deleted:
        sync_withdrawn(db, user_id)
    return deleted


def retire_task(db: sqlite3.Connection, state: AgentState, today: date | None = None, *,
                scoped_care: bool = False) -> None:
    """Apply event changes and topic permission changes in the memory transaction."""
    today = today or date.today()
    operations = list(changes(state.user_input, today))
    if scoped_care:
        # A general interruption rule can expire. Never also turn it into
        # a permanent veto or reinstatement of all appointments.
        operations = [op for op in operations if op.activity != "全部" or op.action not in {"mute", "unmute"}]
    if not operations:
        return
    uid = state.user_id
    previous_scopes = _scopes(db, uid)
    event_changed = False
    has_withdrawn = any(row[1] == "withdrawn" for row in db.execute("PRAGMA table_info(companion_tasks)"))
    if any(op.action in {"mute", "unmute"} for op in operations):
        if not has_withdrawn:
            db.execute("ALTER TABLE companion_tasks ADD COLUMN withdrawn INTEGER NOT NULL DEFAULT 0")
            has_withdrawn = True
        db.execute("""CREATE TABLE IF NOT EXISTS companion_care_scopes (
            user_id TEXT NOT NULL, activity TEXT NOT NULL, due_on TEXT NOT NULL, source_turn_id TEXT NOT NULL,
            PRIMARY KEY(user_id,activity,due_on))""")
    retired = "(t.cancelled AND NOT t.withdrawn)" if has_withdrawn else "t.cancelled"
    rows = db.execute(f"""SELECT t.key,t.due_on,f.value,{retired} FROM companion_tasks t
                           JOIN memory_facts f USING(user_id,key) WHERE t.user_id=?""", (uid,)).fetchall()
    # A contradictory same-turn instruction cannot re-authorize a topic or an appointment.
    for action, name, day, count in operations:
        opposite = {"unmute": "mute", "reinstate": "retire"}.get(action)
        if opposite and any(op.action == opposite and op.activity in {name, "全部", "待办"}
                            and (not op.due or not day or op.due == day) for op in operations):
            continue
        matches = [(key, due, quote, cancelled) for key, due, quote, cancelled in rows
                   if (day == due if day else due >= today.isoformat())
                   and (name == "待办" or name in topics(quote))]
        if name == "待办":
            if len(matches) != 1 or len(labels := topics(matches[0][2])) != 1:
                continue
            name, day = labels.pop(), matches[0][1]
        if action == "mute":
            # A second, independent refusal survives deletion of the earlier source.
            db.execute("""INSERT INTO companion_care_scopes(user_id,activity,due_on,source_turn_id)
                           VALUES(?,?,?,?) ON CONFLICT(user_id,activity,due_on)
                           DO UPDATE SET source_turn_id=excluded.source_turn_id""",
                       (uid, name, day, state.turn_id))
        elif action == "unmute":
            db.execute("""DELETE FROM companion_care_scopes WHERE user_id=? AND activity=?
                          AND (due_on=? OR ?='')""", (uid, name, day, day))
        elif count is None or len(matches) == count:
            for key, _, _, cancelled in matches:
                if cancelled == (action == "retire"):
                    continue
                reset = ",withdrawn=0" if has_withdrawn else ""
                db.execute(f"UPDATE companion_tasks SET cancelled=?{reset} WHERE user_id=? AND key=?",
                           (int(action == "retire"), uid, key))
                event_changed = True
    if has_withdrawn:
        sync_withdrawn(db, uid)
    if event_changed or _scopes(db, uid) != previous_scopes:
        _invalidate(db, uid, _tables(db))


def _due_rows(db: sqlite3.Connection, state: AgentState, today: date, *, include_inactive=False):
    scopes = _scopes(db, state.user_id)
    rows = db.execute(
        """SELECT t.key,f.value,f.source_turn_id,t.due_on,t.cancelled,t.delivered_turn FROM companion_tasks t
           JOIN memory_facts f ON f.user_id=t.user_id AND f.key=t.key
           WHERE t.user_id=? AND f.source_turn_id<>? AND t.due_on BETWEEN ? AND ?
           ORDER BY t.due_on,t.key""",
        (state.user_id, state.turn_id, today.isoformat(), (today+timedelta(days=1)).isoformat()),
    )
    for key, quote, source_turn, due, cancelled, delivered in rows:
        if include_inactive or (not cancelled and delivered in (None, state.turn_id) and not _muted(scopes, quote, due)):
            yield key, quote, source_turn, due


def pending_care(path: Database, state: AgentState, today: date) -> CareTask | None:
    if protected(state) or not care_enabled(path, state.user_id):
        return None
    scope = state.plan.care_scope if state.plan else "skip"
    open_chat = scope == "open_chat" or _RETURN_GREETING.fullmatch(state.user_input.strip()) is not None
    if re.search(r"帮我|请你|翻译|解释|怎么做|请写|别再|先不谈|换个话题|想静静|不必问", state.user_input):
        return None
    topic_keys = {memory.key for memory in state.retrieved_memories} if scope == "same_topic" else set()
    if hold_this_turn(state.user_input) or (not open_chat and not topic_keys):
        return None
    with closing(connect(path)) as db:
        from .settings import care_paused
        if care_paused(db, state, today):
            return None
        spent = db.execute("SELECT key,turn_id FROM companion_care_days WHERE user_id=? AND day=?",
                           (state.user_id, today.isoformat())).fetchone()
        if spent and spent[1] != state.turn_id:
            return None
        for key, quote, source_turn, due_on in _due_rows(db, state, today):
            if (not spent or spent[0] == key) and (open_chat or key in topic_keys):
                return CareTask(key=key, quote=quote, source_turn_id=source_turn, due_on=due_on)
    return None


def deferred_check_in(path: Database, state: AgentState, today: date, draft: str,
                      *, isolated: bool = False) -> str | None:
    """Identify a check-in about a due task even when the writer added it from history."""
    # A permitted follow-up about one activity is not permission for another.
    if state.care_task and not isolated:
        if state.care_task.quote in draft and state.care_task.quote not in followup(state.care_task, today):
            return state.care_task.quote
        for question in (True, False):
            draft = draft.removesuffix(followup(state.care_task, today, question=question))
    clauses = [part for part in re.findall(r"[^。！？!?\n]+[。！？!?]?", draft)
               if _CHECK_IN.search(part) or (not isolated and topics(part))]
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
        paused = hold_this_turn(state.user_input)
        current_topics = topics(state.user_input)
        scopes = _scopes(db, state.user_id)
        if db.execute("SELECT 1 FROM companion_controls WHERE user_id=? AND care=0", (state.user_id,)).fetchone():
            scopes.add(("全部", ""))
        from .settings import care_paused
        if care_paused(db, state, today):
            scopes.add(("全部", ""))
        for activity, day in sorted(scopes):
            for clause in clauses:
                if day:
                    dates = {d.isoformat() for token in _DAY.findall(clause) if (d := due_date(token, today))}
                    if (dates and day not in dates) or (not dates and day < today.isoformat()):
                        continue
                introduced = topics(clause)
                if not paused or not _CHECK_IN.search(clause):
                    introduced -= current_topics
                if activity in introduced or (activity == "全部" and introduced):
                    return clause.strip()
        for key, quote, _, _ in _due_rows(db, state, today, include_inactive=True):
            if state.care_task and state.care_task.key == key:
                continue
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
            current = any(word in state.user_input for word in anchors if word)
            for clause in clauses:
                if current and (not paused or not _CHECK_IN.search(clause)):
                    continue
                if any(word and word in clause for word in anchors):
                    return clause.strip()
    return None


def followup(task: CareTask, today: date | None = None, *, question: bool = True) -> str:
    # A relative date inside an old quote can be misleading on the day itself.
    activity = _ACTIVITY.search(task.quote)
    label = activity[0] if activity else "安排"
    if label.startswith("考"):
        label = "考试"
    if today and task.due_on == today.isoformat():
        if not question:
            return f"今天的{label}，想说的时候我在听。"
        return f"之前提到的{label}，今天想聊聊吗？不急。"
    if today and task.due_on == (today + timedelta(days=1)).isoformat() and (
            "后天" in task.quote or len(_DAY.findall(task.quote)) > 1):
        return f"明天的{label}，" + ("现在想聊聊吗？不急。" if question else "想说的时候我在听。")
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
        if is_cancelled(db, state.user_id, task.key):
            raise DataConflict("这项关怀已停用")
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
