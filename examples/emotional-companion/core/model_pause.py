"""Local stop-send control.

Hold every send channel because free-form subject matching cannot prove that
the excluded topic will not leak. Only a separate explicit UI or CLI action
resumes sending. This flag is attached to the profile, not to the chat.
"""
from __future__ import annotations

from contextlib import closing
import re
from uuid import uuid4

from . import management, reuse_scope
from .schema import DataConflict
from .storage import Database, connect

HOLD = ("已暂停此档案向模型发消息。本条指令没有发送，已有记忆没有删除。"
        "我无法可靠地只拦住一个话题。恢复前请先检查或删除不希望再次使用的内容。")
STOPPED = "此档案已暂停向模型发送消息。这一条没有发送。"
SKIP = "本条没有发给模型，也没有写入记忆。"
ON = "已恢复正常对话。原来获准使用的档案内容可以再次使用。"
ISOLATED = ("已停用这份档案的旧内容。后续对话每次只发送当前消息，不读写记忆，也不使用导入记录。"
            "已有内容仍然保留，恢复前请先核对。")

_TARGET = r"(?:大模型|语言模型|模型|AI|llm|机器人|服务器|云端|后端|第三方接口)"
_SEND = r"(?:发(?:送)?(?:给|到|去|上)|转(?:发)?(?:给|到)|交给|给|递给|提(?:供给|交到)|传(?:给|到|入)|上传(?:给|到)?|喂给|带进|送给|送到)"
_REFUSE = r"(?:不要|别(?!人|的|家)|不同意|不许|不准|禁止|不可|不能|不允许|不想|不用|拒绝|请勿|不希望|停止|暂停|不再|不)"
_STOP = re.compile(
    _REFUSE + r"[^。!?\n;]{0,38}?" + _SEND + r"(?:任何|你的?|后台|当前|本地|本机|外部|远程|其他|其它|第三方|新|那[个台]){0,4}" + _TARGET
    + r"|" + _REFUSE + r"[^。!?\n;]{0,26}?(?:让|要|给|允许|使)" + r"(?:任何|本地|本机|当前|你的?|远程|外部)?" + _TARGET
    + r"(?:再次?|继续|再也)?(?:接收|看到|看见|看|知道|读取|处理|访问)"
    + r"|" + _REFUSE + r"(?:再次?|继续)?(?:请求|调用|接入|连接|联系|使用)(?:任何|本地|当前|你的?|远程|外部)?" + _TARGET
    + r"|(?:do(?:not|n't)|never)(?:send|give|forward|share|pass|submit).{0,60}(?:tothe|toany|toa|withthe|withany|witha)(?:ai|llm|model|cloud|server)",
    re.I)
_ONCE = re.compile(r"只限这次|这一?[条轮次句段]|本[轮次条句段]|这句话|仅本次|this(?:message|turn|sentence)only", re.I)
_REPEAT = re.compile(r"以后|将来|今后|上次|下一?[条次轮]|接下来|以前|之前|先前|刚才|前面|刚刚|过往|旧的?|之后|再也|别再|不要再|不再|从此|一直|往后|永久|所有|任何|每[次条]|never|again|history|previous", re.I)


def request(text: str) -> str:
    """Return 'once', 'hold' or ''. Neither the message nor a tag is stored."""
    value = reuse_scope.actionable(text)
    if not _STOP.search(value):
        return ""
    return "once" if _ONCE.search(value) and not _REPEAT.search(value) else "hold"


def past_veto(text: str) -> bool:
    """No inferred permission. Direct topic bans may be narrower than we can enforce."""
    value = reuse_scope.actionable(text)
    return (reuse_scope.withdrawal(text) and reuse_scope.addresses_history(text)
            or bool(re.search(r"(?:撤回|撤销|收回|取消|不允许|不再允许|不再授权|不授权|拒绝).{0,18}"
                              r"(?:提取|转述|复述|许可|访问|授权|使用|查看|参考|复用|分享|调用|引用|检索)"
                              r".{0,22}(?:之前|先前|以前|过去|上次|聊天内容|旧的?|记录|资料|过往|原话|记忆)", value))
            or bool(re.search(r"(?:^|[,。!;])(?:以后|今后|将来|下回|往后|从此|以后都|下次|还请|请你|你|请){0,4}"
                              r"(?:别再|不要再|不再|禁止|不想再|别|不要|不许|不准)"
                              r"[^,。!;?]{0,18}?(?:再提(?!问|建议|意见|醒|供)|提及|引用|提起|重提|复述|再聊|再说起|转述|拿来举例)", value)
                    and not reuse_scope.temporary(value)))


def isolated(token: str | None) -> bool:
    return bool(token and token.startswith("history-"))


def _active(db, user: str) -> str | None:
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='companion_no_send'").fetchone():
        return None
    row = db.execute("SELECT generation FROM companion_no_send WHERE user_id=?", (user,)).fetchone()
    if row and not row[0]:
        raise DataConflict("无法核对模型暂停状态。")
    return row[0] if row else None


def current(path: Database, user: str) -> str | None:
    if not path.is_file():
        return None
    with closing(connect(path)) as db:
        return _active(db, user)


def set_state(path: Database, user: str, revision: str, *, resume: str | None = None,
              history_only: bool = False) -> None:
    """Switch and rotate the conversation epoch atomically.

    An old resume action cannot override a newer hold. No message content is
    written. Locale, session and quote selection never convey resume authority.
    """
    if not user.strip() or resume is not None and not resume:
        raise ValueError("Missing profile or receipt")
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(connect(path, timeout=10)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        management.ensure_controls(db)
        row = db.execute("SELECT revision FROM companion_controls WHERE user_id=?", (user,)).fetchone()
        if (row[0] if row else "") != revision:
            raise DataConflict("档案已变化，请重新核对。")
        if resume is not None:
            if _active(db, user) != resume:
                raise DataConflict("请重新核对暂停状态。")
            db.execute("DELETE FROM companion_no_send WHERE user_id=?", (user,))
        else:
            db.execute("""CREATE TABLE IF NOT EXISTS companion_no_send (
                        user_id TEXT PRIMARY KEY, generation TEXT NOT NULL)""")
            previous = _active(db, user)
            if history_only and previous and not isolated(previous):
                raise DataConflict("发送仍暂停。")
            generation = ("history-" if history_only else "all-") + uuid4().hex
            db.execute("INSERT OR REPLACE INTO companion_no_send VALUES (?,?)", (user, generation))
        management.retire_pending(db, user)
        db.execute("""INSERT INTO companion_controls(user_id,revision) VALUES (?,?)
                    ON CONFLICT(user_id) DO UPDATE SET revision=excluded.revision""", (user, uuid4().hex))
