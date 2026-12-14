"""Conversation settings in the same user-scoped transaction as memory.

A revision of a default masks its predecessor. A deadline covers the current
default for an interval. An explicit undo can reveal the previous valid rule.
Forgetting a source, by contrast, must not reinstall an older default. A
single-response request is never inserted here. No text is stored for a
withdrawal, and a model proposal cannot issue a grant.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, time
import json
import re

from . import explicit_scope, management
from .schema import DataConflict, MemoryEntity, ReplySettings
from .setting_language import Change, SLOTS, interpret, mask_quotes, disclaimed, own_regions, attributed_control
from .storage import connect


SCHEMA = """
CREATE TABLE IF NOT EXISTS companion_settings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL, slot TEXT NOT NULL, value TEXT NOT NULL,
    issued_on TEXT NOT NULL, until_at INTEGER, source_turn_id TEXT NOT NULL,
    current INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS visible_setting
    ON companion_settings(user_id,current,slot,id);
CREATE TABLE IF NOT EXISTS companion_setting_receipts (
    user_id TEXT NOT NULL, turn_id TEXT NOT NULL, fields TEXT NOT NULL,
    PRIMARY KEY (user_id,turn_id)
);
"""

LABEL = {"listen": "以倾听为主", "advice": "希望听建议", "short": "简短", "long": "展开说",
         "allow": "允许", "deny": "暂停"}
CLARIFY = "我没能确定要改哪条设置或用到什么时候。请再说一下具体安排。"


@dataclass(frozen=True)
class Rule:
    id: int
    slot: str
    value: str
    issued: str
    until: int | None
    source: str

    @property
    def end(self):
        if self.until is not None:
            return datetime.fromtimestamp(self.until, datetime.fromisoformat(self.issued).tzinfo)
        return None


def moment(today: date | None = None, now: datetime | None = None) -> datetime:
    """Use the machine's local zone, or the explicitly supplied evaluation clock."""
    if now is None:
        now = datetime.now().astimezone() if today is None else datetime.combine(today, time(12)).astimezone()
    if now.tzinfo is None or now.utcoffset() is None or (today and today != now.date()):
        raise ValueError("本地日期与带时区的对话时间必须一致")
    return now.replace(microsecond=0)


def _previous(state):
    for message in reversed(state.chat_history):
        if message.role == "user":
            return "" if (management.private_turn(message.content) or management.contains_code(message.content)
                          or management.memory_action(message.content)) else message.content
    return ""


def changes(state, now) -> list[Change]:
    if management.protected(state) or management.contains_code(state.user_input):
        return []
    return interpret(state.user_input, now, _previous(state))


def bind_window(db, state, now, *, pending):
    """Pin relative deadlines at first intake, before any model call.

    The only extra data for an unfinished timed instruction are the absolute
    intake and cutoff. A later retry cannot lengthen a window by reparsing
    'today' or 'two hours' against its own clock.
    """
    key = (state.user_id, state.turn_id)
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='companion_windows'").fetchone():
        if pending:
            # Retire unrelated stale attempts, even if the next turn is only
            # a greeting. A tombstoned id cannot renew the original request.
            scope = (state.user_id,int(now.timestamp()),state.turn_id)
            db.execute("""INSERT OR IGNORE INTO retired_turns
                          SELECT user_id,turn_id FROM companion_windows
                          WHERE user_id=? AND deadline<=? AND turn_id<>?""", scope)
            db.execute("""DELETE FROM companion_pending WHERE user_id=? AND turn_id IN
                          (SELECT turn_id FROM companion_windows
                           WHERE user_id=? AND deadline<=? AND turn_id<>?)""",
                       (state.user_id,*scope))
            db.execute("""DELETE FROM companion_windows
                          WHERE user_id=? AND deadline<=? AND turn_id<>?""",scope)
        row = db.execute("SELECT issued,deadline FROM companion_windows WHERE user_id=? AND turn_id=?",
                         key).fetchone()
        if row:
            issued = datetime.fromisoformat(row[0])
            if now < issued or int(now.timestamp()) >= row[1]:
                raise DataConflict("原请求的时限已经变化，请按当前意愿重新发送")
            return issued
    if not pending:
        return now
    if deadline := _end(changes(state, now)):
        _remember(db, key, now, deadline)
    return now


def _end(ops):
    return min((c.until for c in ops if c.scope == "timed" and c.until), default=None)


def _remember(db, key, issued, until):
    db.execute("""CREATE TABLE IF NOT EXISTS companion_windows(
        user_id TEXT NOT NULL, turn_id TEXT NOT NULL, issued TEXT NOT NULL,
        deadline INTEGER NOT NULL, PRIMARY KEY(user_id,turn_id))""")
    db.execute("INSERT OR IGNORE INTO companion_windows VALUES(?,?,?,?)",
               (*key, issued.isoformat(), int(until.timestamp())))


def keep_window(db, state, issued, ops):
    # A write invalidates earlier attempts. Keep this turn's own deadline.
    if deadline := _end(ops):
        _remember(db, (state.user_id,state.turn_id), issued, deadline)


def rows(db, uid, now) -> list[Rule]:
    at = int(now.timestamp())
    return [Rule(*r) for r in db.execute(
        """SELECT id,slot,value,issued_on,until_at,source_turn_id FROM companion_settings
           WHERE user_id=? AND current=1 AND (until_at IS NULL OR until_at>?) ORDER BY id DESC""", (uid, at))
            if datetime.fromisoformat(r[3]) <= now]


def layers(db, uid, now) -> tuple[dict[str, Rule], dict[str, Rule]]:
    base, timed = {}, {}
    for rule in rows(db, uid, now):
        (base if rule.until is None else timed).setdefault(rule.slot, rule)
    return base, timed


def _remove(db, uid, slot, *, restore):
    db.execute("DELETE FROM companion_settings WHERE user_id=? AND slot=?", (uid, slot))
    if restore:
        _mirror(db, uid, slot, None)


def _legacy_slot(key, value, kind=""):
    """Return the flat default this old fact represents, preserving contextual rules."""
    if key in {"preferred_name","preferred_nickname","nickname","user_name"}:
        return "name"
    if key == "reply_length":
        slot = "length"
    elif kind == "support" or re.fullmatch(r"(?:(?:emotional_)?support|comfort)(?:_preference)?(?:_\d+)?", key):
        from .support_slots import scope
        matched = scope(value)
        if matched == "":
            return "support"
        if matched is not None:
            return None  # E.g. a request limited to exam anxiety.
        slot = "support"
    else:
        return None
    # Unknown legacy semantics (such as precise character caps) are preserved.
    if any(op.slot == slot and op.scope == "base" for op in interpret(value, moment())):
        return slot
    return None


def _mirror(db, uid, slot, desired, *, except_keys=()):
    """Reconcile every unqualified alias, including migrated and numbered keys.

    Preserve unrelated title facts, contextual requests and numeric limits.
    Undo can restore only matching history from the authorized source. A new
    input never makes a different person's or earlier source's value current.
    """
    if slot not in {"name", "length", "support"}:
        return
    active = list(db.execute("""SELECT f.key,f.value,f.source_turn_id,coalesce(e.kind,'')
        FROM memory_facts AS f LEFT JOIN memory_events AS e ON
             e.user_id=f.user_id AND e.key=f.key AND e.source_turn_id=f.source_turn_id
             AND e.owner='' AND e.status='current'
        WHERE f.user_id=?""",(uid,)))
    for key, value, source, kind in active:
        if key in except_keys or _legacy_slot(key,value,kind) != slot:
            continue
        db.execute("""UPDATE memory_events SET status='history'
                    WHERE user_id=? AND key=? AND owner='' AND status='current'""", (uid, key))
        db.execute("DELETE FROM memory_facts WHERE user_id=? AND key=?", (uid, key))
    if desired is None:
        return
    for rid,key,value,kind in db.execute("""SELECT id,key,value,kind FROM memory_events
                WHERE user_id=? AND source_turn_id=? AND owner='' AND status='history'
                ORDER BY id DESC""", (uid, desired.source)):
        if (_legacy_slot(key,value,kind) != slot
                or (slot == "name" and value != desired.value)
                or db.execute("SELECT 1 FROM memory_facts WHERE user_id=? AND key=?",(uid,key)).fetchone()):
            continue
        db.execute("UPDATE memory_events SET status='current' WHERE user_id=? AND id=?", (uid,rid))
        db.execute("INSERT INTO memory_facts VALUES(?,?,?,?)", (uid, key, value, desired.source))
        return


def _withdraw_names(db,uid,text):
    """Remove exactly the rejected values, including predecessors hidden by a later name."""
    rejected = [i for i,v in db.execute(
        "SELECT id,value FROM companion_settings WHERE user_id=? AND slot='name'",(uid,))
        if explicit_scope.forbidden(text,v,durable=True)]
    db.executemany("DELETE FROM companion_settings WHERE user_id=? AND id=?",
                   ((uid,i) for i in rejected))
    return bool(rejected)


def corrects_default(fact, ops, text):
    """Recognize only corrections to an unambiguously identified current setting.

    A speech-act reference ('上回口误') is not a historical date. Preserve
    the ordinary calendar resolver for explicit dates, disclosure anchors,
    additional subjects, historic requests and all non-setting facts.
    """
    if re.search(r"[0-9０-９]|[年月日号]|昨[天晚]|前天|上[周月年]|那天|当时|陈述|告诉|提到|发生|说过|记载|"
                 r"历史|以前的|那[一条个]|那时|过去的|第[一二三四五六七八九十]",text):
        return False
    candidates=[c for c in ops if c.scope=="base" and c.correction]
    if len(candidates)!=1:
        return False
    op=candidates[0]
    if op.slot=="name":
        return fact.key=="preferred_name" and fact.value==op.value
    if op.slot in {"support","length"}:
        return (_legacy_slot(fact.key,fact.value)==op.slot
                and _compact(fact.value) in _compact(op.phrase))
    return False


def relevant(db,state,now,ops,facts):
    """Do not put the hidden default in a writer or critic evidence field.

    A direct question about a previous setting may still retrieve an explicitly
    historical answer. It does not license use of a conflicting current value.
    """
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='companion_settings'").fetchone():
        return facts
    base,timed = layers(db,state.user_id,now)
    temporary = set(timed) | {o.slot for o in ops if o.scope == "turn"}
    result = []
    for f in facts:
        slot = _legacy_slot(f.key, f.value, f.kind)
        if slot and not f.historical and (slot in temporary or (
                slot in base and f.source_turn_id != base[slot].source)):
            continue
        result.append(f)
    return result


def _undo(db, uid, op, now) -> str:
    choices = [r for r in rows(db, uid, now)
               if (not op.slot or op.slot == r.slot)
               and (not op.target or (op.target == "base") == (r.until is None))]
    if not choices or (not op.slot and len({r.slot for r in choices}) > 1):
        return ""
    old = choices[0]
    db.execute("DELETE FROM companion_settings WHERE id=? AND user_id=?", (old.id, uid))
    if old.until is None:
        db.execute("""UPDATE companion_settings SET current=1 WHERE id=(
                   SELECT max(id) FROM companion_settings WHERE user_id=? AND slot=? AND until_at IS NULL)""",
                   (uid, old.slot))
        _mirror(db, uid, old.slot, layers(db, uid, now)[0].get(old.slot))
    return old.slot


def _compact(s):
    return re.sub(r"[\s，,。；;！!？?“”‘’「」『』\"']", "", s)


def _shield(text, ops):
    """Return permissible independent substrings, separated by opaque barriers.

    Substring checks against the whole candidate miss facts which begin in
    the middle of a temporary name and end in the next independent clause.
    Work in the opposite direction: prove that the *entire* candidate comes
    from one of the surviving regions.
    """
    permitted = "〔引文〕".join(_compact(mask_quotes(x)) for x in own_regions(text))
    blocked = []
    for op in ops:
        if op.scope == "base" and op.slot in {"length", "support"}:
            continue
        phrase = _compact(op.phrase)
        if op.slot == "name" and op.value:
            blocked.append(_compact(op.value))
        if phrase:
            blocked.append(phrase)
    for phrase in sorted(set(blocked), key=len, reverse=True):
        permitted = permitted.replace(phrase, "〔引文〕")
    return permitted.split("〔引文〕")


def _legacy_grant(fact):
    return fact.key in {"preferred_name", "nickname", "user_name", "preferred_nickname",
                        "support_preference", "reply_length"} or bool(re.search(
        "叫我|喊我|称呼我|给我.{0,8}建议|回复.{0,6}(?:简|详|短|长)|主动.{0,8}(?:问|关)", fact.value))


def admit(facts, state, ops):
    """Do not let a second extractor convert a scoped request into a free-text fact."""
    text = state.user_input
    if disclaimed(text):
        return []  # No second route around a global speech-act veto.
    available = _shield(text, ops)
    reported = "〔引文〕" in mask_quotes(text)
    protected_control = attributed_control(text)
    names = [op.value for op in ops if op.scope == "base" and op.slot == "name"]
    if len(set(names)) > 1:
        raise DataConflict("一次只确认一个长期称呼，请重新说明")
    name = names[-1] if names else ""
    result = []
    for fact in facts:
        if name and fact.key in {"preferred_name", "nickname", "user_name", "preferred_nickname"}:
            if fact.key == "preferred_name" and fact.value == name:
                result.append(fact)
            continue
        content = _compact(fact.value)
        if (ops or protected_control or (reported and _legacy_grant(fact))) and not any(content in part for part in available):
            continue
        if fact.key == "reply_length" and any(c.slot == "length" and c.scope != "base" for c in ops):
            continue
        result.append(fact)
    if name and name in text and not any(m.key == "preferred_name" for m in result):
        result.append(MemoryEntity(key="preferred_name", value=name, source_turn_id=state.turn_id))
    return result


def commit(db, state, ops, now, extracted):
    """Apply after consuming the reservation, before saving normal facts or building a receipt."""
    uid = state.user_id
    if not ops and not db.execute("SELECT 1 FROM sqlite_master WHERE name='companion_settings'").fetchone():
        # Reading and writing ordinary facts must not change a legacy schema.
        return (), False, "", False
    changed = []
    correction = False
    notice = ""
    db.execute("PRAGMA secure_delete=ON")
    dirty = db.execute("DELETE FROM companion_settings WHERE user_id=? AND until_at<=?",
                       (uid, int(now.timestamp()))).rowcount > 0
    expired = dirty
    name = next((m for m in extracted if m.key == 'preferred_name'), None)
    if not any(op.slot == "name" and op.scope == "base" for op in ops):
        if name:
            # A legacy positive name declaration must not leave an older default in force.
            dirty |= bool(db.execute("DELETE FROM companion_settings WHERE user_id=? AND slot='name' AND until_at IS NULL",
                                     (uid,)).rowcount)
    if _withdraw_names(db,uid,"。".join(own_regions(state.user_input))):
        changed.append("name")
        correction = True
    for op in ops:
        if op.scope == "turn":
            continue
        if op.scope == "clarify":
            notice = CLARIFY
            continue
        slot = op.slot
        if op.scope == "undo":
            slot = _undo(db, uid, op, now)
            if not slot:
                notice = CLARIFY
                continue
        elif op.scope == "clear":
            _remove(db, uid, slot, restore=True)
            notice = f"已清除{SLOTS[slot]}设置。若还要删除历史资料，请在记忆管理中核对来源。"
        else:
            if op.scope == "base":
                if op.correction:
                    db.execute("""DELETE FROM companion_settings WHERE user_id=? AND slot=?
                                  AND until_at IS NULL AND current=1""", (uid, slot))
                db.execute("""UPDATE companion_settings SET current=0
                              WHERE user_id=? AND slot=? AND until_at IS NULL""", (uid, slot))
                # Normal append will supersede keys present in this same transaction.
                # Also retire old defaults when the model extracts nothing, or
                # assigns the replacement to a different numbered key.
                _mirror(db, uid, slot, None, except_keys={f.key for f in extracted})
            db.execute("""INSERT INTO companion_settings(user_id,slot,value,issued_on,until_at,source_turn_id)
                          VALUES(?,?,?,?,?,?)""", (uid, slot, op.value, now.isoformat(),
                                                   int(op.until.timestamp()) if op.until else None, state.turn_id))
        correction |= op.correction
        changed.append(slot)
    if dirty or changed:
        management._invalidate(db, uid, management._tables(db))
    return (changed, correction, notice, expired)


def receipt(db, state, fields):
    if any(fields):
        db.execute("INSERT INTO companion_setting_receipts VALUES(?,?,?)",
                   (state.user_id, state.turn_id, json.dumps(fields, ensure_ascii=False)))


def _care_notice(db, state, now, rule):
    """A narrow, database-backed receipt, never a promise of future outreach."""
    if not rule or rule.source != state.turn_id:
        return ""
    ops = changes(state,now)
    if len(ops) != 1 or ops[0].slot != "care" or ops[0].scope not in ("base","timed"):
        return ""
    compact = lambda text: re.sub(r"[,，。!！\s]","",text)
    if compact(ops[0].phrase) != compact(state.user_input):
        return ""
    until = rule.end
    limit = "默认情况下，" if until is None else f"到 {until:%m月%d日 %H:%M:%S} 为止，"
    if rule.value=="deny":
        return limit+"我不会在聊天中主动问候你。"
    control = db.execute("SELECT care FROM companion_controls WHERE user_id=?",
                         (state.user_id,)).fetchone()
    message = ("已记录默认偏好。你允许我在聊天中主动问候。" if until is None else
               f"已记录。{limit}你允许我在聊天中主动问候。")
    if control and not control[0]:
        message += "主动关怀总开关仍然关闭。"
    return message


def _view(db, state, now):
    uid = state.user_id
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='companion_settings'").fetchone():
        return None
    base, timed = layers(db, uid, now)
    selected = {**base, **timed}
    record = db.execute("SELECT fields FROM companion_setting_receipts WHERE user_id=? AND turn_id=?",
                        (uid, state.turn_id)).fetchone()
    changed, correction, notice, expired = json.loads(record[0]) if record else ([], False, "", False)
    if changed == ["care"] and not correction and not notice:
        notice = _care_notice(db,state,now,selected.get("care"))
    active = {slot: rule.value for slot, rule in selected.items()}
    until = min((r.until for r in timed.values()), default=None)
    temporary = set(timed)
    for op in changes(state, now):
        if op.scope == "turn":
            active[op.slot] = op.value
            temporary.add(op.slot)
    if "name" in active and explicit_scope.forbidden(state.user_input, active["name"]):
        del active["name"]
    if not active and not changed and not notice and not selected and not expired:
        return None
    return ReplySettings(active=active, sources={k:v.id for k,v in selected.items()},
                         temporary=sorted(temporary), due=until, isolate_history=expired, changed=changed, correction=correction, notice=notice)


def for_turn(path, state, now):
    if management.protected(state):
        return None
    with closing(connect(path)) as db:
        db.execute("BEGIN")
        if not db.execute("SELECT 1 FROM memory_turns WHERE user_id=? AND turn_id=?",
                          (state.user_id, state.turn_id)).fetchone():
            raise DataConflict("本次设置已被其他更改替代")
        return _view(db, state, now)


def verify(db, state, now):
    bind_window(db, state, now, pending=False)
    if state.settings and _view(db, state, now) != state.settings:
        raise DataConflict("撰写期间对话设置已发生变化或到期，请重新发起本轮")


def cards(db, uid, existing):
    """Minimal authorized values for the owner's memory manager (never injected into prompts)."""
    current = moment()
    first = {r.id for group in layers(db, uid, current) for r in group.values()}
    for record in db.execute("""SELECT id,slot,value,issued_on,until_at,source_turn_id
                               FROM companion_settings WHERE user_id=? ORDER BY id DESC""", (uid,)):
        rule = Rule(*record)
        if rule.until is None and any(x["source_turn_id"] == rule.source and
                (x["key"] == {"name":"preferred_name", "length":"reply_length"}.get(rule.slot)
                 or (rule.slot == "support" and x.get("kind") == "support")) for x in existing):
            continue
        scope = "默认" if rule.until is None else f"有效至 {rule.end.isoformat(timespec='seconds')}"
        if rule.until and rule.until <= current.timestamp():
            scope = "已到期"
        label = rule.value if rule.slot == "name" else LABEL[rule.value]
        yield dict(key="setting_" + rule.slot, value=f"{SLOTS[rule.slot]} · {label}（{scope}）",
                   source_turn_id=rule.source, recorded_on=rule.issued[:10], event_on=rule.issued[:10],
                   status="current" if rule.id in first else "history", kind="control")


def forget(db, uid, source):
    if source is None:
        return db.execute("DELETE FROM companion_settings WHERE user_id=?", (uid,)).rowcount
    # Do not delete unrelated sources, or turn a forgotten default into an undo.
    count = db.execute("DELETE FROM companion_settings WHERE user_id=? AND source_turn_id=?", (uid, source)).rowcount
    return 0 if db.execute("SELECT 1 FROM memory_events WHERE user_id=? AND source_turn_id=?", (uid, source)).fetchone() else count


def edited(db, uid, source, new_id, key, value):
    if key == "preferred_name":
        db.execute("""UPDATE companion_settings SET source_turn_id=?, value=?
                      WHERE user_id=? AND source_turn_id=? AND slot='name' AND until_at IS NULL""",
                   (new_id, value, uid, source))
    else:
        slot = "length" if key == "reply_length" else "support"
        ops = [c for c in interpret(value, moment()) if c.slot == slot and c.scope == "base"]
        if len(ops) == 1:
            db.execute("""UPDATE companion_settings SET source_turn_id=?,value=? WHERE user_id=?
                          AND source_turn_id=? AND slot=? AND until_at IS NULL""",
                       (new_id, ops[0].value, uid, source, slot))
        else:
            db.execute("""DELETE FROM companion_settings WHERE user_id=? AND source_turn_id=?
                          AND slot=? AND until_at IS NULL""", (uid, source, slot))


def visible_history(history, now):
    """Do not let recently expired or one-turn instructions survive as chat examples."""
    start = 0
    for i, m in enumerate(history):
        if m.role == "user" and (management.private_turn(m.content) or interpret(m.content, now) or disclaimed(m.content) or attributed_control(m.content)
                                 or ("〔引文〕" in mask_quotes(m.content) and re.search(
                                    r"叫我|称呼我|主动问|主动关|给我建议|以后请|长期|默认", m.content))):
            start = i + 1
            if start < len(history) and history[start].role == "assistant":
                start += 1
    return history[start:]


def muted(state) -> bool:
    return bool(state.settings and state.settings.active.get("care") == "deny")


def style(state, *, reduced):
    """Pass only the currently applicable behavior, never the ledger or its old values."""
    prefs = state.settings
    if not prefs:
        return {}
    result = {}
    if value := prefs.active.get("length"):
        result["length"] = "自然简短" if value == "short" else "在有依据的范围内展开"
    if not reduced and "name" in prefs.active and not re.search("别叫|不要叫|不用称呼|别用称呼|别用名字|不用名字", state.user_input):
        result["address"] = prefs.active["name"]
    if muted(state):
        result["care"] = "不主动问近况，不从旧话题发起追问"
    return result


def confirmation(state):
    """Acknowledge only a real, committed change. Keep ordinary conversations with the writer."""
    p = state.settings
    if not p:
        return ""
    if p.notice:
        return p.notice
    if not p.correction:
        return ""
    names = "、".join(SLOTS[x] for x in dict.fromkeys(p.changed))
    return f"好的，已按你的更正调整{names}设置。"


def correction_only(state):
    # Never replace a separate request with a short settings notice.
    return bool(confirmation(state) and len(re.split("[。！？!?；;\n]", state.user_input.strip("。！？!?；;\n"))) == 1
                and not re.search(r"顺便|另外|还想|同时|然后|此外|因为|但是|为什么|能不能|怎么做|可不可以|帮我", state.user_input))


def boundary_crossed(path, state, now, *, revision=None, check_adjacent=False):
    """A reply may repeat a name on the next day, even without its original instruction."""
    if not state.chat_history or str(path) == ":memory:":
        return False
    # Only the in-transaction hash check may see an adjacent literal source on
    # a correction. Model inputs and histories always use the default policy.
    if ((explicit_scope.isolate(state.user_input) and not check_adjacent)
            or any(c.scope != "clarify" for c in changes(state,now))):
        return True
    if state.settings and (state.settings.isolate_history or state.settings.correction):
        return True
    if isinstance(path, str):
        from pathlib import Path
        path = Path(path)
    if not path.is_file():
        return False
    with closing(connect(path)) as db:
        db.execute("BEGIN")
        if revision is None and db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='companion_controls'").fetchone() and db.execute(
                "SELECT 1 FROM companion_controls WHERE user_id=? AND revision<>''", (state.user_id,)).fetchone():
            return True  # An unversioned caller cannot vouch for post-deletion history.
        if state.stored_turn or not db.execute("SELECT 1 FROM sqlite_master WHERE name='companion_settings'").fetchone():
            return False
        return bool(db.execute("SELECT 1 FROM companion_settings WHERE user_id=? AND until_at<=? LIMIT 1",
                               (state.user_id, int(now.timestamp()))).fetchone())


def care_paused(db, state, today):
    """The low-level care API can be used without invoking the full graph."""
    if state.settings is not None and "care" in state.settings.active:
        return muted(state)
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='companion_settings'").fetchone():
        return False
    base, timed = layers(db, state.user_id, moment(today))
    choice = timed.get("care") or base.get("care")
    return bool(choice and choice.value == "deny")
