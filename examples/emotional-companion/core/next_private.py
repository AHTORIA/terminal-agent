"""Explicit one-turn privacy request. Only an opaque generation is stored.

The caller processes local controls before normal chat or model construction.
Keep the latch through failures, retries, changes of page and new chats. Consume
only a successfully delivered new turn, never another page's newer request.
"""
from __future__ import annotations

from contextlib import closing
import re
import unicodedata
from uuid import uuid4

from .storage import Database, connect
from .reuse_scope import actionable

ACK = ("下一条聊天消息不写入记忆，也不会放进之后的模型对话。"
       "这项设置只保存一个开关，本条指令没有发给模型。"
       "下一条仍会交给当前模型处理，请勿发送密码或密钥。")
NOTICE = "下一条聊天消息将单独处理，不写入记忆。当前模型仍会收到该消息。"
_CN_TARGET = r"(?:下(?:一|1)?(?:条(?:消息|信息|内容|发言)?|句(?:话)?|段(?:话|文字|内容)?|轮(?:对话)?)|接下来(?:我(?:要)?说的)?(?:的|这)?(?:一|1)?(?:句|条|段|轮))"
_CN_GUARD = (r"(?:免(?:记|存)|(?:别|不要|请勿|不用|不能|不必|不想|不希望|不许|不允许|不同意|禁止|拒绝|不)"
             r"[^。！？!?\n]{0,25}?(?:记(?!得吗)|保存|留存|保留|存[档储下]|归档|入档|留档|备份|留痕|写入|存入|存起来|存(?:$|[。，,！!?])))")
_EN_TARGET = r"\b(?:my|the|this)?\s*next\s+(?:message|sentence|turn|reply|post)\b"
_EN_GUARD = (r"\b(?:do\s+not|don['’]t|never|not\s+to|must(?:\s+not|n['’]t))"
             r"\s+(?:be\s+)?(?:save|remember|keep|store|archive|persist|record|log|retain)(?:d|ed)?\b")


def requested(text: str) -> bool:
    value = re.sub(r"[\u200b-\u200f\u2060\ufeff]", "", unicodedata.normalize("NFKC", text))
    # Quoted reports and translation tasks are not scope changes.
    value = re.sub(r'“[^”]*”|「[^」]*」|"[^"]*"', "", value)
    for clause in re.split(r"[。!?\n;]", value):
        compact = re.sub(r"\s+", "", clause)
        if re.search(_CN_TARGET, compact) and re.search(_CN_GUARD, compact):
            scoped = actionable(compact)
            # A reference to a future return to ordinary conversation is
            # not a request to suppress that future message.
            scoped = re.sub(_CN_TARGET + r"(?:再|就|照常|恢复|照旧|还是|继续正常){1,4}"
                            r"(?:恢复|正常|照常|照旧|如常|即可)?(?=[,。!?;]|$)", "", scoped)
            if re.search(_CN_TARGET, scoped) and re.search(_CN_GUARD, scoped):
                return True
        if re.search(_EN_TARGET, clause, re.I) and re.search(_EN_GUARD, clause, re.I):
            return True
    return False


def arm(path: Database, user: str, *, quote_veto_revision: str | None = None) -> str:
    if not user.strip():
        raise ValueError("Missing privacy scope")
    path.parent.mkdir(parents=True, exist_ok=True)
    token = uuid4().hex
    with closing(connect(path, timeout=10)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if quote_veto_revision is not None:
            from .episode_book import hold_in_transaction
            hold_in_transaction(db, user, quote_veto_revision)
        db.execute("""CREATE TABLE IF NOT EXISTS companion_next_private (
                    user_id TEXT PRIMARY KEY, generation TEXT NOT NULL)""")
        db.execute("""INSERT INTO companion_next_private VALUES (?,?)
                   ON CONFLICT(user_id) DO UPDATE SET generation=excluded.generation""", (user, token))
    return token


def current(path: Database, user: str) -> str | None:
    if not path.is_file():
        return None
    with closing(connect(path, timeout=10)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='companion_next_private'").fetchone():
            return None
        row = db.execute("SELECT generation FROM companion_next_private WHERE user_id=?", (user,)).fetchone()
    if row and not row[0]:
        raise ValueError("Invalid privacy generation")
    return row[0] if row else None


def finish(path: Database, user: str, token: str | None) -> bool:
    if not token:
        return False
    with closing(connect(path, timeout=10)) as db, db:
        deleted = db.execute("DELETE FROM companion_next_private WHERE user_id=? AND generation=?",
                             (user, token)).rowcount
    return bool(deleted)
