"""User-scoped controls on a caller-authenticated database."""
from __future__ import annotations

import re
import sqlite3
import unicodedata
from contextlib import closing
from datetime import date
from uuid import uuid4

from .storage import Database, connect
from . import music_record, key_privacy, next_private, reuse_scope


def _normalized(text: str) -> str:
    return re.sub(r"[\u200b-\u200f\u2060\ufeff]", "", unicodedata.normalize("NFKC", text))


def contains_code(text: str) -> bool:
    """Block even line-wrapped credentials before a model request or an edit."""
    return bool(re.search(r"echo[12]_[A-Za-z0-9_-]{43}", re.sub(r"\s+", "", _normalized(text)), re.I))


def memory_action(text: str) -> str:
    """Route direct management requests to confirmation, never mutate by NLP."""
    text = re.sub(r"“[^”]*”|「[^」]*」|(?<!\w)'[^']*'|\"[^\"]*\"", "内容", _normalized(text).strip())
    # A polite preface does not cancel a later, independently imperative clause.
    # Direct requests open a local confirmation. No natural-language delete is executed.
    for fragment in [text, *re.split(r"[。!?\n;,]", text)[1:]]:
        fragment = fragment.strip()
        if action := _direct_request(fragment):
            return action
    return ""


def _direct_request(request: str) -> str:
    english = re.sub(r"^(?:(?:please|kindly|now)\s*,?\s+)?"
                     r"(?:(?:(?:would|could|can|will)\s+you|I\s+(?:want|need)\s+you\s+to)\s+)?"
                     r"(?:please\s+)?", "", request, flags=re.I)
    if re.match(r"forget\s+(?:me|my|the|all|about|everything|this|that|what|内容)\b|"
                r"(?:delete|erase|clear|remove|wipe)\s+(?:everything|all|my\s+(?:name|address|number|"
                r"profile|data|memor(?:y|ies)|information|details|history|chat|personal|phone|preferred|saved|"
                r"favorite)|that|what\s+I|(?:the|your)\s+(?:saved\s+)?(?:memor(?:y|ies)|record|data))\b",
                english, re.I):
        return "forget"
    if re.match(r"(?:edit|correct|modify|update|change)\s+"
                r"(?:(?:the|my|your)\s+)?(?:stored\s+|saved\s+)?(?:memor(?:y|ies)|profile|personal\s+data|"
                r"records?|what\s+you\s+remember)\b", english, re.I):
        return "edit"
    request = re.sub(r"\s+", "", request)
    imperative = re.match(r"^(?:请|麻烦|拜托|希望你|帮我|你能|你可以|能否|能不能|我想请你|我希望你|我想让你)", request)
    request = re.sub(r"^(?:(?:请你?|麻烦你?|拜托你?|希望你|帮我|你能不能|你能|能否|能不能|可以|"
                     r"能|我想请你|我希望你|我想让你|你可以|现在|马上|直接|彻底|永久)[，,：:]?)+", "", request)
    if re.match(r"^(?:请勿|请别|别|不|不要|别再|千万别|记得|不能|我不想)(?:再)?忘", request):
        return ""
    subject = (r"记忆|档案|资料|记录|聊天历史|对话历史|存的|保存的|记住的|个人信息|关于我的|"
               r"我的?(?:住址|地址|名字|生日|手机号|学校)|我.{0,10}(?:说过|刚才|之前|告诉你|提过|提到)")
    action = r"删[除掉去]?|清[空除掉理]|抹[去掉除]|移除|撤回"
    if (re.match(r"^(?:从(?:你的?)?(?:记忆|档案|记录)(?:中|里)?)?(?:忘记|忘掉|忘了)"
                 r"(?:我的?|你|刚才|上次|关于|之前|从前|那|这|所有|全部|一切|内容|有关|曾|过去)", request)
            or (imperative and re.match(r"^忘(?:掉|记).+", request))
            or re.match(r"^(?:把|将).{1,100}(?:忘掉|忘记|忘了)", request)
            or (re.match(rf"^(?:我想|我要|从.{{1,10}}[中里])?(?:{action})", request)
                and (re.search(subject, request) or request.startswith(("删除我的", "删掉我的"))))
            or (re.match(rf"^(?:把|将).{{1,100}}(?:{action})", request) and re.search(subject, request))
            or (re.match(r"^(?:别|不要)(?:再)?(?:保留|留存)", request) and re.search(subject, request))):
        return "forget"
    editable = r"记忆|档案|保存的资料|记录|记住的|记得的"
    if (re.match(rf"^(?:我想|我要|把|将)?(?:修改|编辑|修正|改正|更改|更新).{{0,24}}(?:{editable})", request)
            or re.match(rf"^(?:把|将).{{0,24}}(?:{editable}).{{0,24}}(?:改|编辑|修正|更新)", request)):
        return "edit"
    return ""


def protected(state) -> bool:
    """Respect both a caller-bound scope and explicit privacy in this message."""
    return getattr(state, "off_record", False) or private_turn(state.user_input)


def private_turn(text: str) -> bool:
    from .setting_language import privacy_clauses
    return next_private.requested(text) or reuse_scope.isolate(text) or bool(re.search(r"(?:别|不要|不用|不能|不必|不想|不希望|请勿|不许|不许可|不允许|不同意|拒绝|禁止|不可|无需)"
                          r"[^。！？!?\n]{0,36}?"
                          r"(?:记(?!得吗)|保存|存储|存档|归档|入档|记录|留存|留档|备份|持久化|写入|存(?:下|进|入|起来|到|着|[。!,?;]|$))|"
                          r"不(?:留痕|存档|记录|留档|入库|要留底)|隐私模式|仅这次说|仅限本轮|不入记忆|"
                          r"(?:密码|验证码|密钥)(?:是|为|[：:]|\s)|"
                          r"\b(?:do\s+not|don['’]t|never)\s+(?:save|remember|store|archive|persist|record|log|retain)\b",
                          privacy_clauses(_normalized(text)), re.I))


def ensure_controls(db: sqlite3.Connection) -> None:
    db.execute("""CREATE TABLE IF NOT EXISTS companion_controls (
        user_id TEXT PRIMARY KEY, revision TEXT NOT NULL DEFAULT '', care INTEGER NOT NULL DEFAULT 1)""")


def _control(path: Database, user_id: str) -> tuple[str, bool]:
    if path.is_file():
        with closing(connect(path)) as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='companion_controls'").fetchone():
                row = db.execute("SELECT revision,care FROM companion_controls WHERE user_id=?", (user_id,)).fetchone()
                if row:
                    return row[0], bool(row[1])
    return "", True


def care_enabled(path: Database, user_id: str) -> bool:
    return _control(path, user_id)[1]


def get_revision(path: Database, user_id: str) -> str:
    return _control(path, user_id)[0]


def mark_revision(db, user_id: str, turn_id: str, revision: str) -> None:
    """Tie a local invalidation to its committing chat turn, in the same transaction."""
    db.execute("""CREATE TABLE IF NOT EXISTS companion_revision_origin
        (user_id TEXT PRIMARY KEY, turn_id TEXT NOT NULL, revision TEXT NOT NULL)""")
    db.execute("INSERT OR REPLACE INTO companion_revision_origin VALUES(?,?,?)",
               (user_id, turn_id, revision))


def revision_for(path: Database, user_id: str, turn_id: str) -> tuple[str, bool]:
    """Read the revision and distinguish an own correction from external deletion."""
    if not path.is_file():
        return "", False
    with closing(connect(path)) as db:
        db.execute("BEGIN")
        names = _tables(db)
        if "companion_controls" not in names:
            return "", False
        row = db.execute("SELECT revision FROM companion_controls WHERE user_id=?", (user_id,)).fetchone()
        current = row[0] if row else ""
        if not current or not {"companion_revision_origin", "memory_turns"} <= names:
            return current, False
        own = db.execute("""SELECT 1 FROM companion_revision_origin JOIN memory_turns USING(user_id,turn_id)
                         WHERE user_id=? AND turn_id=? AND revision=?""", (user_id,turn_id,current))
        return current, bool(own.fetchone())


def retire_pending(db: sqlite3.Connection, user_id: str) -> None:
    """Revoke unfinished requests without retaining their quotes or digests.

    Call in the same transaction as the change. The committing request, if
    any, must first remove its reservation. A reader never revokes another
    request merely by inspecting the account.
    """
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='companion_pending'").fetchone():
        return
    db.execute("""INSERT OR IGNORE INTO retired_turns
                SELECT user_id,turn_id FROM companion_pending WHERE user_id=?""", (user_id,))
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='companion_windows'").fetchone():
        db.execute("""DELETE FROM companion_windows WHERE user_id=? AND turn_id IN
                   (SELECT turn_id FROM companion_pending WHERE user_id=?)""",(user_id,user_id))
    db.execute("DELETE FROM companion_pending WHERE user_id=?", (user_id,))


def set_care_enabled(path: Database, user_id: str, enabled: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(connect(path)) as db, db:
        ensure_controls(db)
        db.execute("BEGIN IMMEDIATE")
        db.execute("""INSERT INTO companion_controls(user_id,revision,care) VALUES (?,?,?)
            ON CONFLICT(user_id) DO UPDATE SET revision=excluded.revision, care=excluded.care""",
                   (user_id, uuid4().hex, int(enabled)))
        # Do not replay receipts from a different care setting, even a round
        # where the original reader happened to find no records.
        _invalidate(db, user_id, _tables(db))


def _tables(db: sqlite3.Connection) -> set[str]:
    return {r[0] for r in db.execute("SELECT name FROM sqlite_master")}


def list_memories(path: Database, user_id: str) -> list[dict]:
    if not path.is_file():
        return []
    with closing(connect(path)) as db:
        db.execute("BEGIN")
        names = _tables(db)
        result = []
        if "memory_events" in names:
            fields = ("key", "value", "source_turn_id", "recorded_on", "status", "event_on", "kind")
            result.extend(dict(zip(fields, row)) for row in db.execute(
                """SELECT key,value,source_turn_id,recorded_on,status,event_on,kind
                   FROM memory_events WHERE user_id=? ORDER BY id DESC""", (user_id,)))
        if "companion_tasks" in names:
            from .care import is_cancelled
            for item in result:
                if item["kind"]=="task" and item["status"]=="current":
                    k = item["key"]
                    if is_cancelled(db,user_id,k,include_withdrawn=False):
                        item["status"]="cancelled"
                    elif is_cancelled(db,user_id,k):
                        item["status"]="muted"
        seen = {(r["key"], r["source_turn_id"], r["value"]) for r in result}
        for table in ("memory_facts", "memory_title_facts"):
            if table in names:
                for key, value, source in db.execute(
                    f"SELECT key,value,source_turn_id FROM {table} WHERE user_id=?", (user_id,)
                ):
                    if (key, source, value) not in seen:
                        result.append(dict(key=key, value=value, source_turn_id=source,
                                           recorded_on="", status="current"))
        if "companion_episodes" in names:
            from .episode_book import cards as quote_cards
            result.extend(quote_cards(db, user_id))
        if "companion_care_scopes" in names:
            from .care import scope_label
            for activity, due, source in db.execute(
                "SELECT activity,due_on,source_turn_id FROM companion_care_scopes WHERE user_id=?", (user_id,)
            ):
                result.append(dict(key="care_control", value=scope_label(activity, due), source_turn_id=source,
                                   recorded_on="", status="current", kind="control"))
        if "companion_settings" in names:
            from .settings import cards
            result.extend(cards(db, user_id, result))
        if "companion_tools" in names:
            for name, receipt, source in db.execute(
                "SELECT name,receipt,turn_id FROM companion_tools WHERE user_id=?", (user_id,)
            ):
                if name == "play_music":
                    receipt = music_record.safe(receipt)
                result.append(dict(key=name, value=receipt, source_turn_id=source,
                                   recorded_on="", status="history"))
        return result


def _invalidate(db: sqlite3.Connection, user_id: str, names: set[str]) -> None:
    retire_pending(db, user_id)
    if "companion_setting_receipts" in names:
        db.execute("DELETE FROM companion_setting_receipts WHERE user_id=?", (user_id,))
    if "companion_windows" in names:
        db.execute("DELETE FROM companion_windows WHERE user_id=?", (user_id,))
    if "companion_revision_origin" in names:
        db.execute("DELETE FROM companion_revision_origin WHERE user_id=?", (user_id,))
    if "companion_tools" in names:
        music_record.redact_old(db, user_id)
    # A later receipt may contain an earlier quote. Invalidate the user's turn
    # caches and reject stale retries by ID without retaining their contents.
    if "memory_turns" in names:
        db.execute("""CREATE TABLE IF NOT EXISTS retired_turns (
            user_id TEXT,turn_id TEXT,PRIMARY KEY(user_id,turn_id))""")
        db.execute("""INSERT OR IGNORE INTO retired_turns
                   SELECT user_id,turn_id FROM memory_turns WHERE user_id=?""", (user_id,))
        db.execute("DELETE FROM memory_turns WHERE user_id=?", (user_id,))
    db.execute("""INSERT INTO companion_controls(user_id,revision) VALUES (?,?)
               ON CONFLICT(user_id) DO UPDATE SET revision=excluded.revision""", (user_id, uuid4().hex))


def forget(path: Database, user_id: str, source_turn_id: str | None = None) -> int:
    """Remove a whole source turn and derived data. Never promote a superseded value."""
    if not path.is_file():
        return 0
    with closing(connect(path, timeout=10)) as db, db:
        db.execute("PRAGMA secure_delete=ON")
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN IMMEDIATE")
        ensure_controls(db)
        names = _tables(db)
        if source_turn_id is not None and {"memory_events", "memory_facts"} <= names:
            from .support_slots import reconcile
            reconcile(db, user_id)
        if source_turn_id is not None:
            key_privacy.revoke(db,user_id,source_turn_id=source_turn_id)
        where = "user_id=?"
        args = (user_id,)
        if source_turn_id is not None:
            where += " AND source_turn_id=?"
            args += (source_turn_id,)
        if "companion_care_days" in names:
            if source_turn_id is None:
                db.execute("DELETE FROM companion_care_days WHERE user_id=?", args)
            else:
                # Redact both possible references, but keep the daily limit. Removing the
                # originating task or the response must not authorize an extra prompt.
                db.execute(f"""UPDATE companion_care_days SET key='',turn_id=''
                    WHERE user_id=? AND (turn_id=? OR
                    key IN (SELECT key FROM memory_facts WHERE {where}))""", (*args, *args))
        if "companion_tasks" in names:
            if source_turn_id is None:
                db.execute("DELETE FROM companion_tasks WHERE user_id=?", args)
            else:
                db.execute("""DELETE FROM companion_tasks WHERE user_id=? AND key IN
                    (SELECT key FROM memory_facts WHERE user_id=? AND source_turn_id=?)""",
                           (user_id, *args))
        changed = 0
        if "companion_edit_sources" in names and source_turn_id is not None:
            from .adjacent_edit import forget_dependents
            changed += forget_dependents(db, user_id, source_turn_id)
        if "companion_settings" in names:
            from .settings import forget as forget_settings
            changed += forget_settings(db, user_id, source_turn_id)
        if "companion_care_scopes" in names:
            if source_turn_id is None:
                changed += db.execute("DELETE FROM companion_care_scopes WHERE user_id=?", args).rowcount
            else:
                from .care import forget_scopes
                changed += forget_scopes(db, user_id, source_turn_id)
        if "companion_episodes" in names:
            changed += db.execute(f"DELETE FROM companion_episodes WHERE {where}", args).rowcount
        if "episode_members" in names and source_turn_id is None:
            # A content wipe is not consent to return to legacy automatic
            # extraction or a remote model. Preserve local-only access and
            # require a fresh per-message grant, even for former auto users.
            db.execute("CREATE TABLE IF NOT EXISTS episode_per_turn (user_id TEXT PRIMARY KEY)")
            db.execute("""INSERT OR IGNORE INTO episode_per_turn(user_id)
                          SELECT user_id FROM episode_members WHERE user_id=?""", (user_id,))
        for table in ("memory_events", "memory_facts", "memory_title_facts", "companion_tools"):
            if table in names:
                clause = where.replace("source_turn_id", "turn_id") if table == "companion_tools" else where
                count = db.execute(f"DELETE FROM {table} WHERE {clause}", args).rowcount
                if table in ("memory_events", "companion_tools") or "memory_events" not in names:
                    changed += count
        _invalidate(db, user_id, names)
        return changed


def can_edit(group: list[dict]) -> bool:
    """A multi-fact turn or a tool receipt cannot safely be rewritten in isolation."""
    return (len(group) == 1 and group[0].get("kind") in {"fact", "emotion", "support"}
            and group[0].get("status") in {"current", "history"})


def _same_scope(key: str, kind: str, previous: str, replacement: str) -> bool:
    """Reject detectable changes in field or speaker. Ambiguous edits need a fresh turn."""
    from . import timeline

    text = _normalized(replacement).strip()
    if (timeline.classify(key, replacement) != kind
            or re.search(r"[。;!?\n\r]", text.rstrip("。!"))
            or re.search(r"(?:我(?:的)?(?:朋友|同事|同学|室友|家人|老师)|他|她)"
                         r"(?:最近|之前|现在|其实|很|也|更|最)?(?:喜欢|讨厌|住|叫|在|感到|有点|说|的名字)", text)):
        return False
    if key == "preferred_name":
        return not re.search(r"请|不要|别再|叫我|我叫|称呼|昵称|名字|[,:。!?]", text)
    if key == "reply_length":
        return bool(re.search(r"字|句|段|长|短|简洁|精简|详细|篇幅|words?|sentences?|short|brief", text, re.I))
    if kind == "support":
        from .explicit_scope import standing_support
        from .support_slots import scope
        if not standing_support(text):
            return False
        old, new = scope(previous), scope(replacement)
        if (old or new) and old != new:
            return False
        return bool(timeline.SUPPORT.search(text)
                    and (not timeline.MOMENT.search(text) or timeline.DURABLE.search(text)))
    if re.search(r"喜欢|偏爱|爱好|兴趣", previous) and re.search(
        r"(?:我的?)?(?:住址|地址|名字|姓名|生日|手机号|邮箱|工作单位|身份证)(?:是|为|改成|:)|我住在|我叫", text
    ):
        return False
    # A free-form extracted key can itself contain part of the old value.
    # Keeping such a key would leak the removed token in later known_keys.
    old_words = set(re.findall(r"[a-z0-9]{4,}", previous.casefold()))
    return not any(token not in text.casefold() for token in old_words.intersection(key.split("_")))


def _preserves_date(replacement: str, event_on: str, today: date) -> bool:
    from . import timeline

    # time_window returns the first match. Reject additional or unresolvable
    # dates rather than silently retaining a different date from the editor.
    dates = timeline.DATE.findall(replacement)
    relative = re.findall(r"昨天|昨日|前天|今天|今日|昨晚|上个?月|这个?月|本月|"
                          r"[一二三四五六七八九十\d]{1,3}(?:天|周|星期)前", replacement)
    if len(dates) + len(relative) > 1 or re.search(
        r"下个?月|明天|后天|(?:上|下|这|本)(?:周|星期)|(?:周|星期)[一二三四五六日天]|个月[前后]", replacement
    ):
        return False
    if not dates and re.search(r"前年|去年|今年|明年|\d{4}年", replacement):
        return False
    window = timeline.time_window(replacement, today)
    return not window or (window != "invalid" and event_on.startswith(window))


def correct_memory(path: Database, user_id: str, source: str, replacement: str,
                   *, today: date | None = None) -> str:
    """Replace one user-confirmed quote with new provenance, preserving event time and status."""
    from . import timeline
    from .local_tools import requested_tools
    from .memory import _save_fact, _title_owner
    from .schema import MemoryEntity

    today = today or date.today()
    replacement = replacement.strip()
    if (not path.is_file() or not replacement or len(replacement) > 4096
            or private_turn(replacement) or timeline.NONFACT.search(replacement)
            or timeline.QUESTION.search(replacement) or requested_tools(replacement)
            or memory_action(replacement) or contains_code(replacement)):
        raise ValueError("请填写确定的陈述，移除凭证、指令、假设和问题。")
    with closing(connect(path, timeout=10)) as db, db:
        db.execute("PRAGMA secure_delete=ON")
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN IMMEDIATE")
        names = _tables(db)
        if "memory_events" not in names:
            raise ValueError("没有可修正的来源。")
        from .support_slots import reconcile
        reconcile(db, user_id)
        rows = db.execute("""SELECT id,key,owner,value,event_on,kind,status FROM memory_events
                           WHERE user_id=? AND source_turn_id=?""", (user_id, source)).fetchall()
        if len(rows) == 1 and rows[0][6] not in {"current", "history"}:
            raise ValueError("请先删除这个来源，再重新说明事件和日期。")
        if (len(rows) != 1 or rows[0][5] not in {"fact", "emotion", "support"}
                or ("companion_care_scopes" in names and db.execute(
                    "SELECT 1 FROM companion_care_scopes WHERE user_id=? AND source_turn_id=?", (user_id,source)).fetchone())
                or ("companion_tools" in names and db.execute(
                    "SELECT 1 FROM companion_tools WHERE user_id=? AND turn_id=?", (user_id, source)).fetchone())):
            raise ValueError("来源已变化或不适合单条修正。")
        row_id, key, owner, previous, event_on, kind, status = rows[0]
        if (replacement == previous or _title_owner(key, replacement) != owner
                or not _preserves_date(replacement, event_on, today)
                or not _same_scope(key, kind, previous, replacement)):
            raise ValueError("请更改内容并保留原对象与事件日期。")
        changed = key_privacy.revoke(db,user_id,source_turn_id=source,replacement=replacement)
        key = changed.get(key,key)
        edit_id = "edit_" + uuid4().hex
        edited = MemoryEntity(key=key, value=replacement, source_turn_id=edit_id,
                              event_on=event_on, recorded_on=today.isoformat(),
                              historical=status != "current", kind=kind)
        # Reuse the same index builder and deletion cascade as ordinary writes.
        db.execute("DELETE FROM memory_events WHERE user_id=? AND id=?", (user_id, row_id))
        timeline.insert_event(db, user_id, owner, edited, status)
        if status == "current":
            _save_fact(db, user_id, edited)
        if "companion_settings" in names:
            from .settings import edited as update_settings
            update_settings(db, user_id, source, edit_id, key, replacement)
        ensure_controls(db)
        _invalidate(db, user_id, names)
        return edit_id
