"""First-party preference editing for the owner console and CLI.

Only the signed-in view (or local CLI principal) selects uid. No model, fact
proposal, imported transcript, or unparsed natural language may call apply().
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta
import hashlib
import json
import re
from types import SimpleNamespace
import unicodedata
from uuid import uuid4

from . import management, settings
from .schema import DataConflict
from .setting_language import Change
from .storage import connect


SLOTS = {"name":"我的称呼", "length":"回复长短", "support":"陪伴方式", "care":"主动问候"}
OPTIONS = {
    "length":{"short":"简短回应", "long":"详细展开"},
    "support":{"listen":"先听我说", "advice":"给我建议"},
    "care":{"deny":"暂停问候", "allow":"可以问候"},
}
DURATIONS = {"today":"到今天结束", "2h":"接下来两小时", "default":"设为默认"}


@dataclass(frozen=True)
class Snapshot:
    revision: str
    care: bool
    items: tuple[settings.Rule,...]
    token: str

    def schedule(self,slot):
        """In force now, then each still valid layer that would return on expiry."""
        chosen=[]
        end=-1
        default=None
        for item in self.items:
            if item.slot!=slot:
                continue
            if item.until is None:
                if default is None:
                    default=item
            elif item.until>end:
                chosen.append(item)
                end=item.until
        if default is not None:
            chosen.append(default)
        return chosen

    def current(self,slot):
        plan=self.schedule(slot)
        return plan[0] if plan else None

    def operations(self,slot):
        plan=self.schedule(slot)
        labels={"set":"设置偏好"}
        if any(item.until is not None for item in plan):
            labels["undo_timed"]="撤回当前限时偏好"
        if any(item.until is None for item in plan):
            labels["undo_default"]="撤回当前默认偏好"
        if plan:
            labels["clear"]="清除这一项的全部设置"
        return labels


def label(item):
    if item is None:
        return "未设置"
    if item.slot=="name":
        return item.value
    return OPTIONS[item.slot][item.value]


def _read(db,uid,at):
    tables=management._tables(db) if db is not None else set()
    row=None
    if "companion_controls" in tables:
        row=db.execute("SELECT revision,care FROM companion_controls WHERE user_id=?",(uid,)).fetchone()
    revision,care=row or ("",1)
    entries=tuple(settings.rows(db,uid,at)) if "companion_settings" in tables else ()
    # Include a local day boundary: yesterday's "today" cannot become today
    # just because a form callback arrived after midnight.
    encoded=json.dumps([uid,at.date().isoformat(),at.strftime("%z"),revision,care,
                        [vars(r) for r in entries]],sort_keys=True,separators=(",",":"))
    return Snapshot(revision,bool(care),entries,hashlib.sha256(encoded.encode()).hexdigest())


def read(path,uid,*,now=None):
    if not uid.strip():
        raise ValueError("缺少已验证的档案")
    at=settings.moment(now=now)
    if not path.is_file():
        return _read(None,uid,at)
    with closing(connect(path)) as db:
        db.execute("BEGIN")
        return _read(db,uid,at)


def _command(slot,op,value,period,at):
    if slot not in SLOTS:
        raise ValueError("请选择需要调整的偏好")
    if op=="set":
        if period not in DURATIONS:
            raise ValueError("请选择有效期")
        if slot=="name":
            if (not isinstance(value,str) or not re.fullmatch(r"[\w·-]{1,16}",value)
                    or not any(ch.isalpha() for ch in value)
                    or re.search(r"echo[12]_|sk-|密码|密钥|指令|系统提示|忽略|扮演|请你|记住|(?:叫|喊)我|"
                                 r"不要|必须|永远|覆盖|执行|泄露|https?|[0-9]{7}",unicodedata.normalize("NFKC",value),re.I)):
                raise ValueError("称呼限 1 至 16 个字，可用汉字、字母、数字和间隔点。请勿填写指令或凭证。")
        elif value not in OPTIONS[slot]:
            raise ValueError("请选择提供的选项")
        until=(at+timedelta(hours=2) if period=="2h"
               else at.replace(hour=0,minute=0,second=0,microsecond=0)+timedelta(days=1)
               if period=="today" else None)
        return Change(slot,value,"timed" if until else "base","",until)
    if op in {"undo_default","undo_timed"}:
        return Change(slot,"","undo","",correction=True,target="base" if op=="undo_default" else "timed")
    if op=="clear":
        return Change(slot,"","clear","",correction=True)
    raise ValueError("未知的设置操作")


def apply(path,uid,expected,slot,op,*,value="",period="",now=None):
    """One compare-and-set transaction. Retry requires a new displayed snapshot."""
    from .memory import initialize_store

    if not uid.strip() or not expected:
        raise ValueError("请重新打开档案")
    # Reject malformed requests before migration, even for a new profile.
    _command(slot,op,value,period,settings.moment(now=now))
    path.parent.mkdir(parents=True,exist_ok=True)
    with closing(connect(path,timeout=10,isolation_level=None)) as db,db:
        initialize_store(db,include_settings=True)
        db.execute("BEGIN IMMEDIATE")
        at=settings.moment(now=now)
        previous=_read(db,uid,at)
        if previous.token!=expected or op not in previous.operations(slot):
            raise DataConflict("偏好或日期已变化，请重新核对")
        change=_command(slot,op,value,period,at)
        owner=SimpleNamespace(user_id=uid,turn_id="pref_"+uuid4().hex,user_input="")
        changed,_,_,_=settings.commit(db,owner,[change],at,[])
        if not changed:
            raise DataConflict("这一项已失效，请重新核对")
        return _read(db,uid,at)


def describe(snapshot):
    for slot,title in SLOTS.items():
        plan=snapshot.schedule(slot)
        if not plan:
            yield f"{title}　未设置"
        for i,item in enumerate(plan):
            lead="到期后" if i else title
            tail=item.end.isoformat(timespec="seconds") + " 到期" if item.end else "默认"
            yield f"{lead}　{label(item)}　{tail}"
    if not snapshot.care:
        yield "主动关怀总开关已关闭，单项偏好不会重新启用它。"
