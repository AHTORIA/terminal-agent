"""A local edit on an immediately preceding, committed object description.

This deliberately small grammar covers an elliptical replacement of one
attribute followed by a question about that object. It does not call a
provider, infer a relationship, retrieve across sessions or broaden consent.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
from uuid import uuid4

from . import episode_book, management, timeline, settings, key_privacy, listening
from .local_tools import requested_tools
from .schema import DataConflict, MemoryEntity, ResponsePlan

_COLOUR = (r"(?:浅|深|淡|亮|暗|墨|藏|奶|天|米|粉|暖|冷|银|金|翠|宝|灰|橘|湖|茶|雾|玫|砖|酒|草|咖啡|橄榄|薰衣草)?"
           r"(?:红|黄|蓝|白|黑|绿|紫|橙|粉|青|灰|棕|金|银|褐|铜|米|橘|咖啡|卡其|透明)色")
_SIZE = r"(?:[1-9][0-9]{0,3}(?:\.[0-9]{1,2})?|[一二三四五六七八九十两百]{1,5})(?:厘米|毫米|公分|米|毫升|升|克|公斤|千克|英寸|寸|码|号)"
_ATTR = re.compile(_COLOUR + "|" + _SIZE)
_CHANGE = re.compile(
    r"^(?:(?:对不起|抱歉|等等|不对|哎呀|啊)[，,]?\s*)?"
    r"(?:(?:我|刚才|刚刚|之前|上句|那句|上一次){0,3}(?:说错|写错|记错|弄错|搞错|口误)(?:了)?|(?:我)?(?:更正|纠正)(?:一下)?)"
    r"[\s,，:：。]*?(?:其实|应该|实际|正确的)?(?:是|为|改成|要改成|改为)"
    r"(?P<value>"+_COLOUR+"|"+_SIZE+r")(?:的)?(?:哦|呀|啊)?[。!！,，；;]\s*"
    r"(?P<ask>[^。；;？！!?\r\n]{4,56})[？?]?$")
_VERB = r"(?:做|画|捏|织|缝|雕|绣|买|选|挑|订|拿|领|种|养|拼|印|拍|挑选|设计|制作|收到|买到)"
_NOUN = r"[\u3400-\u9fff]{1,12}?"
_COUNT = r"(?:[一]?[个只件张条副双套辆本朵枚幅把块盏顶串盆架台艘匹扇顶把座])?"
_SOURCE = re.compile(
    rf"(?P<when>今天|刚才|刚刚|刚)?(?P<ba>把)?"
    rf"我(?:刚刚|今天|刚才|亲手|自己|刚|新|已经|终于){{0,3}}(?P<verb>{_VERB})"
    rf"(?P<form>的是|的|了|好[了的]|过){_COUNT}"
    rf"(?P<object>(?P<value>{_ATTR.pattern})的?(?P<noun>{_NOUN}))"
    r"(?P<end>送去(?:烧|烧制|展览|装裱|展出|修理|维修|参展)|送走|做好|拿回家|拿去展览|带回家|完成|完工|寄出|取回来|放好|收好|装好|晾好)?(?P<particle>啦|了|呀|呢)?"
    r"(?:[，,。！!；;]\s*(?P<mood>(?:我|现在|今天|此刻|感觉|心里|这会儿){0,3}(?:有点儿?|有些|很|挺|特别|真|好|非常)?"
    rf"(?:{timeline.FEELING.pattern})))?"
    r"(?:[，,。！!；;]\s*(?:我)?(?:只想(?:要)?(?:有人|你)听我(?:说|讲)|只要你听我说|听我说就好|先听我说|你听着就好))?[。！!]?$")
_REJECT = re.compile(
    r"他|她|它的|别人|朋友|同学|室友|家人|孩子|同事|店员|爸|妈|邻居|对方|老师"
    r"|(?<!特)别|不要|不准|不许|不用|不想|忘[记了]|取消|忽略|删除|撤回|收回|暂停|停用|不留|改口|不记得|前提|扮演"
    r"|没|不是|也许|可能|似乎|好像|听说|转述|不确定|如果|或者|还是|打算|准备|计划|想买|想做|明天|下周|等我"
    r"|提醒|播放|音乐|密码|凭证|称呼|名字|叫我|保密|秘密|隐私|账号|说过|故事|假设|小说|以下|转发|提到|问我"
    r"|[“”「」『』《》\x22'\x60\\\[\]{}<>@/]|[\r\n]")
_UNSAFE_NOUN = re.compile(
    r"和|跟|或|以及|还有|又|加上|也|与|而|配|才|送|带去|后来|能|叫|帮|一起|给|写|到|去|是|有|第|我|你"
    r"|这|那|说|请|再|但|的|把|了|刚|很|不|好|坏|放|拿|正在|已经|死|受伤|走丢|丢失|坏掉|去世|不见|离开|退休|生病|飞走|停在|落在|跑|并|退货|换货|随后|然后|但是|后来|掉|碎|裂|被|却|由于|可能|看|就|给|想|要|成了|让|像|等|因为|吗|吧|之前"
    r"|[一二两三四五六七八九十][个只件张条副双对套匹头辆本朵枚幅把块位]")
_ACTION = rf"我(?:刚才|之前|亲手|自己|刚刚|刚)?(?P<verb>{_VERB})(?:的|了|过|好的)"
_ATTR_NAME = r"颜色|尺寸|大小|长度|重量|容量|规格|尺码"
_ASK = re.compile(
    rf"(?:(?:那)?你(?:还)?(?:记得|记不记得|能告诉我)|还记得|记得|请问|告诉我)?"
    rf"{_ACTION}(?:是|的)?(?:什么|哪件|哪样)(?:东西|物品|作品)?"
    rf"(?:、|，|,|和|又|是|，?它是)?(?:又?是)?(?:什么|哪个|哪种|多大|多少)?(?P<attr>{_ATTR_NAME})(?:是什么|是多少)?(?:吗|来着|呢)?")
_LOOKUP = re.compile(
    rf"^(?:你(?:还)?记得|还记得|请问)?(?:上次|之前|那天|上回|刚才)?{_ACTION}"
    rf"(?:那[个只件张条本盏顶盆])?(?P<noun>{_NOUN})(?:是|的)?"
    rf"(?:什么|哪种|多少)?(?P<attr>{_ATTR_NAME})(?:是什么|是多少)?(?:来着|吗|呢)?[?？]?$")
KIND = "adjacent_edit"
_PREFIX = "更正后，"
_STORED = re.compile(rf"{_PREFIX}(?P<verb>{_VERB})的是(?P<value>{_ATTR.pattern})的(?P<noun>{_NOUN})")
_UNITS = {"颜色": ("色",), "尺码": ("码", "寸"), "长度": ("米", "厘米", "毫米", "公分", "英寸", "寸"),
          "容量": ("升", "毫升"), "重量": ("克", "千克", "公斤")}
_UNITS["尺寸"] = _UNITS["大小"] = _UNITS["长度"] + _UNITS["尺码"]
_UNITS["规格"] = _UNITS["尺寸"] + _UNITS["容量"] + _UNITS["重量"]


@dataclass(frozen=True)
class Request:
    verb: str
    attr: str
    value: str = ""
    noun: str = ""


def _unit(value):
    if value.endswith("色"):
        return "色"
    return re.sub(r"^[0-9.一二三四五六七八九十两百]+", "", value)


def _valid(text):
    return (len(text) <= 200 and not _REJECT.search(text) and not requested_tools(text)
            and not management.contains_code(text) and not management.memory_action(text)
            and not management.private_turn(text) and not episode_book.intention(text)
            and not settings.disclaimed(text))


def detect(text):
    """Only an explicit first-person question can select either repair or lookup."""
    if not isinstance(text, str) or len(text) > 125:
        return None
    if m := _CHANGE.fullmatch(text.strip()):
        q = _ASK.fullmatch(m["ask"])
        if q and _valid(text) and not listening.explicit(text):
            return Request(q["verb"], q["attr"], value=m["value"])
    elif (q := _LOOKUP.fullmatch(text.strip())) and _valid(text) and not _UNSAFE_NOUN.search(q["noun"]):
        return Request(q["verb"], q["attr"], noun=q["noun"])
    return None


def parse_source(text):
    if len(text) > 200 or not (m := _SOURCE.fullmatch(text.strip())):
        return None
    if (not _valid(text) or _UNSAFE_NOUN.search(m["noun"]) or _unit(m["value"]) == "号"
            or timeline.FEELING.search(m["noun"])
            or len(list(_ATTR.finditer(text))) != 1 or (m["ba"] and not m["end"])
            or ((m["form"] == "的" or m["particle"] in ("了", "啦")) and not m["end"]) or timeline.NONFACT.search(text)):
        return None
    return m


def _literal(m):
    return m.string[m.string.index("我"):m.end("object")]


def _original(key):
    return bool(re.fullmatch(r"object_[0-9a-f]{32}", key))


def extract(state):
    """Keep the original literal spans separate. Do not save a request to listen as a fact."""
    if not (m := parse_source(state.user_input)):
        return None
    rows = [MemoryEntity(key="object_" + uuid4().hex, value=_literal(m), source_turn_id=state.turn_id)]
    if m["mood"]:
        rows.append(MemoryEntity(key="feeling_" + uuid4().hex, value=m["mood"], source_turn_id=state.turn_id))
    return rows


def proposal(state, *, book, ops):
    if book or ops or management.protected(state):
        return None
    return detect(state.user_input)


def plan():
    return ResponsePlan(intent="按明确的更正或提问核对物品", tone="简短自然",
                        steps=["有唯一依据时回答，缺少依据就说明需要补充什么。"],
                        personal_fact_query=True, care_scope="skip")


def _match(db, state, request, today):
    """Ground the omitted noun using the adjacent receipt and the live fact together."""
    h = state.chat_history
    if not state.adjacent_turn_id or len(h) < 2 or h[-1].role != "assistant" or h[-2].role != "user":
        return None
    source, uid = h[-2].content, state.user_id
    m = parse_source(source)
    if "应该" in state.user_input or "要改成" in state.user_input:
        return None
    if (not m or m["verb"] != request.verb or _unit(m["value"]) != _unit(request.value)
            or _unit(request.value) not in _UNITS[request.attr] or m["value"] == request.value):
        return None
    receipt = db.execute("""SELECT turn_id,input_hash FROM memory_turns
        WHERE user_id=? ORDER BY rowid DESC LIMIT 1""", (uid,)).fetchone()
    if (not receipt or receipt[0] != state.adjacent_turn_id
            or receipt[1] != hashlib.sha256(source.encode("utf-8")).digest()):
        return None
    prior = receipt[0]
    if db.execute("SELECT 1 FROM companion_tools WHERE user_id=? AND turn_id=?", (uid, prior)).fetchone():
        return None
    rows = db.execute("""SELECT id,key,owner,value,event_on,kind,status,recorded_on
                         FROM memory_events WHERE user_id=? AND source_turn_id=?""", (uid, prior)).fetchall()
    targets = [r for r in rows if _ATTR.search(r[3])]
    if len(targets) != 1:
        return None
    rid, key, owner, old, event, kind, status, recorded = targets[0]
    if (status != "current" or owner or kind != "fact" or event != recorded or recorded != today.isoformat()
            or old not in {_literal(m), m["object"]} or key in {"preferred_name", "reply_length", "support_preference"}
            or not db.execute("""SELECT 1 FROM memory_facts WHERE user_id=? AND key=? AND value=?
                   AND source_turn_id=?""", (uid, key, old, prior)).fetchone()):
        return None
    return rid, key, prior, f'{_PREFIX}{request.verb}的是{request.value}的{m["noun"]}'


def commit(db, state, request, today):
    """Replace one object atomically. No cache, event or key may retain its superseded value."""
    if not db.in_transaction:
        raise DataConflict("需要在当前记忆事务中核对。")
    target = _match(db, state, request, today)
    if not target:
        return []
    rid, key, prior, description = target
    uid = state.user_id
    db.execute("PRAGMA secure_delete=ON")
    renamed = key_privacy.revoke(db, uid, event_id=rid, replacement=description)
    management._invalidate(db, uid, management._tables(db))
    if db.execute("DELETE FROM memory_events WHERE user_id=? AND id=?", (uid, rid)).rowcount != 1:
        raise DataConflict("这条记录已经变化。")
    item = MemoryEntity(key=renamed.get(key, key), value=description, source_turn_id=state.turn_id,
                        kind=KIND, recorded_on=today.isoformat(), event_on=today.isoformat())
    timeline.insert_event(db, uid, "", item, "current")
    # The noun and its new attribute have different authorship turns. A
    # deletion of either must withdraw the merged row, including its index.
    db.execute("""CREATE TABLE IF NOT EXISTS companion_edit_sources(
        user_id TEXT NOT NULL, noun_turn TEXT NOT NULL,
        event_id INTEGER PRIMARY KEY REFERENCES memory_events(id) ON DELETE CASCADE)""")
    db.execute("""INSERT INTO companion_edit_sources(user_id,noun_turn,event_id)
        SELECT user_id,?,id FROM memory_events
        WHERE user_id=? AND key=? AND source_turn_id=? AND kind=?""",
               (prior, uid, item.key, state.turn_id, KIND))
    return [item]


def forget_dependents(db, uid, turn_id):
    """Caller owns the transaction and the usual receipt invalidation."""
    rows = db.execute("""SELECT e.id,e.source_turn_id FROM companion_edit_sources d
        JOIN memory_events e ON e.user_id=d.user_id AND e.id=d.event_id
        WHERE d.user_id=? AND d.noun_turn=? AND e.kind=?""", (uid, turn_id, KIND)).fetchall()
    for rid, source in rows:
        key_privacy.revoke(db, uid, event_id=rid)
        db.execute("""DELETE FROM memory_facts WHERE user_id=? AND source_turn_id=?
            AND key=(SELECT key FROM memory_events WHERE id=? AND user_id=?)""", (uid, source, rid, uid))
        db.execute("DELETE FROM memory_events WHERE id=? AND user_id=?", (rid, uid))
    return len(rows)


def lookup(db, state, request, today):
    """No lexical neighbour, historical fallback or second user's memory may supply the answer."""
    rows = db.execute("""SELECT key,value,source_turn_id,recorded_on,event_on,kind FROM memory_events
        WHERE user_id=? AND status='current' AND instr(value,?)>0 ORDER BY (kind=? OR key GLOB 'object_*') DESC LIMIT 2""",
                      (state.user_id, request.noun, KIND)).fetchall()
    if not rows or not any(row[5] == KIND or _original(row[0]) for row in rows):
        return None
    if len(rows) != 1:
        return []
    key, value, source, recorded, event, kind = rows[0]
    if (not recorded or not event or max(recorded, event) > today.isoformat()
            or ("刚才" in state.user_input and (recorded != today.isoformat() or source != state.adjacent_turn_id))):
        return []
    m = _STORED.fullmatch(value) if kind == KIND else _SOURCE.fullmatch(value)
    if not m or m["noun"] != request.noun or m["verb"] != request.verb or _unit(m["value"]) not in _UNITS[request.attr]:
        return []
    return [MemoryEntity(key=key, value=value, source_turn_id=source, recorded_on=recorded, event_on=event, kind=kind)]


def answer(state):
    """Use only a receipt checked by verify_snapshot. Lack of a target is not a claim about the world."""
    if (not state.stored_turn or state.plan != plan() or state.tool_receipts or state.care_task
            or management.protected(state) or not (r := detect(state.user_input))):
        return ""
    rows = state.extracted_memories + state.retrieved_memories
    if not rows:
        if r.value:
            if "应该" in state.user_input or "要改成" in state.user_input:
                return f"你是想改成{r.value}，还是原本就是{r.value}？"
            return f"你更正为{r.value}了。具体指哪件东西？"
        return f"我没法确定你指的是哪件{r.noun}，能再给我一点线索吗？"
    if len(rows) != 1 or (rows[0].kind != KIND and not _original(rows[0].key)):
        return ""
    row = rows[0]
    m = _STORED.fullmatch(row.value) if row.kind == KIND else _SOURCE.fullmatch(row.value)
    if (row.historical or not row.recorded_on or not m or m["verb"] != r.verb
            or _unit(m["value"]) not in _UNITS[r.attr] or bool(r.value) != (row.source_turn_id == state.turn_id)
            or (r.value and (row.kind != KIND or r.value != m["value"])) or (r.noun and r.noun != m["noun"])):
        raise DataConflict("找不到与本轮一致的更正依据。")
    return f'你{r.verb}的是{m["value"]}的{m["noun"]}。'
