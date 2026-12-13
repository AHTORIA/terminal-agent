"""Bound quoted instructions to their author, argument and time scope.

English/Chinese string heuristics are deliberately conservative. This module never
turns implicit feedback into a new persistent directive.
"""
from __future__ import annotations

import re

from . import support, timeline

_LOCAL = re.compile(r"此刻|今天|今日|今晚|现在|刚才|这(?:一)?(?:次|轮|回|会儿|几天|周|个月)|"
                    r"本(?:次|轮|周|月)|暂时|临时|眼下|先别|仅限|只限|就这|下次还是|^一会儿")
_ROUTINE = re.compile(r"平时|平常|每次|每回|以后|今后|通常|默认|长期|一直|下次也|总是|习惯|喜欢|"
                      r"(?:当)?我.{1,10}(?:的时候|时)(?:希望|更|习惯|请|想|喜欢)")
_OTHER = re.compile(r"(?:妹妹|姐姐|弟弟|哥哥|妈妈|爸爸|同事|朋友|同学|家人|室友|老师|同桌|"
                    r"伴侣|闺蜜|孩子|亲戚|他|她|对方|别人|家人|猫|狗|宠物)(?:的|也|让我|说|让|要|想|叫|喜欢|希望|是|问)")
_NAME = r"(?:叫我|喊我|称呼我(?:为)?|我叫|我的?(?:名字|昵称|称呼)(?:是|叫|改为|改成))"
_STOP = re.compile(r"^(?:(?:从现在起|今后|以后|今天|这次|这轮|平时|现在|暂时|麻烦你?|请你?|你|就|先|都|永远|从今往后|希望你)\s*)*"
                   r"(?:(?:我)?(?:不希望|不想让|不准|不要|别|不必|不许|不用)(?:你)?(?:再|继续|一直|总是)?"
                   r"(?:叫|称呼|喊)我(?:为)?|我(?:并)?不叫|我(?:已经)?不再叫|我的名字不是)\s*(.*)$")
_CONFIRMED = re.compile(r"以后|今后|从现在起|从今往后|永远|别再|不要再|不再|我(?:并)?不叫|我的名字不是")
_ALIAS = re.compile(r"^(?:我|现在|目前|平时|平常|通常|以后|今后|一直|默认|从现在起|就|也|还是|直接|"
                    r"改成|请你?|麻烦你?|希望你|你|可以|都|一般|叫做|您好|你好|大家|更正[:：]?)*$")
_POLITE = re.compile(r"(?:就好|就行|就可以|即可|好了|好啦|好|吧|呀|哦|啊|啦|了|呢)*$")


def _clean(text: str) -> str:
    return text.strip(" \t，,。!！；;“”‘’「」『』\"'")


def allows_name(text: str, value: str) -> bool:
    """Never use a name copied from a third party, question or temporary role play."""
    raw=_clean(value)
    if not raw or len(raw)>48 or re.search(r"[。;；，,!?！？\n]|叫我|我叫|称呼我|喊我",raw):
        return False
    for line in re.split(r"[。；;！!\n]",text):
        if (raw not in line or _LOCAL.search(line) or timeline.NONFACT.search(line)
                or re.search(r"假装|扮演|演戏|写作|小说|转述|转告|比如|[?？]|[吗么]$|说过",line)
                or _OTHER.search(line)):
            continue
        for phrase in re.split("[，,]",line):
            phrase=phrase.strip()
            if phrase==raw and not re.search(r"叫|是|喜欢|不要|别人|希望|今天|昨天|名字|我|他|她",raw):
                # Compatibility with short, standalone self-introductions.
                if len(raw)<=16 and len(line)==len(raw) and raw==value:
                    return True
            expr=re.fullmatch(r"(.*?)"+_NAME+r"\s*[“「‘『\"']?"+re.escape(raw)+
                              r"[”」’』\"']?\s*(.*)",phrase)
            if expr and _ALIAS.fullmatch(expr[1]) and _POLITE.fullmatch(expr[2]):
                return True
    return False


def bans(text: str, *, durable: bool=False):
    """Yield argument plus permitted terminal particles. Do not match partial names."""
    for line in re.split(r"[。；;！？!?\n]",text):
        if timeline.NONFACT.search(line) or _OTHER.search(line):
            continue
        for clause in support._authored_clauses(line):
            m=_STOP.fullmatch(clause)
            if m and (not durable or (_CONFIRMED.search(clause) and not _LOCAL.search(line))):
                yield _clean(m[1])


def forbidden(text: str, name: str, *, durable: bool=False) -> bool:
    return any((s.startswith(name) and _POLITE.fullmatch(s[len(name):])) or
               s in ("之前的名字","原来的名字","那个名字","以前的称呼","名字","昵称","")
               for s in bans(text,durable=durable))


def violates(text: str, draft: str) -> bool:
    for arg in bans(text):
        word=_POLITE.sub("",arg)
        if word and word in draft:
            return True
    return False


def isolate(text: str) -> bool:
    return bool(timeline.CORRECTION.search(text) or next(bans(text),None) is not None)


def withdraw_name(db, state) -> bool:
    """Retire an explicit retraction even if the LLM proposes no writes.

    A request to stop using a name is not a deletion. It stays visible to its
    owner as history, never as an active address or a substitute for a new name.
    """
    old=db.execute("""SELECT value,source_turn_id FROM memory_facts
                     WHERE user_id=? AND key='preferred_name'""",(state.user_id,)).fetchone()
    if not old or not forbidden(state.user_input,old[0],durable=True):
        return False
    from .management import _invalidate, _tables
    db.execute("""UPDATE memory_events SET status='history' WHERE user_id=?
                AND key='preferred_name' AND owner='' AND status='current'""",(state.user_id,))
    db.execute("DELETE FROM memory_facts WHERE user_id=? AND key='preferred_name'",(state.user_id,))
    _invalidate(db,state.user_id,_tables(db))
    return True


def permit_recall(text, item) -> bool:
    if item.key!="preferred_name":
        return True
    if forbidden(text,item.value):
        return False
    return not item.historical or bool(re.search(r"最初|以前|之前|原先|最早|当时|那时|过去|最开始|历史|改过",text))


def standing_support(text: str) -> tuple[str,...]:
    """Require the recurrence marking to qualify this particular support request."""
    found=[]
    for raw in re.split(r"[。！？!?；;\n]",text):
        if not raw.strip() or len(raw)>180 or not timeline.SUPPORT.search(raw):
            continue
        if (timeline.NONFACT.search(raw) or _OTHER.search(raw)
                or re.search(r"[“「『‘\"]|说过|写过|例如|比如|扮演|模仿",raw)):
            continue
        # A comma may complete a condition but cannot promote an unrelated sentence.
        parts=[part.strip() for part in re.split(r"[,，]",raw)]
        for i,c in enumerate(parts):
            if not timeline.SUPPORT.search(c) or _LOCAL.search(c):
                continue
            start=i
            if i:
                prev=parts[i-1]
                if (_ROUTINE.search(prev) and not _LOCAL.search(prev)
                        and re.search(r"(?:平时|以后|今后|每次|通常|平常|默认|下次也|习惯|时|时候|每回|之后|后|希望你)$",prev)):
                    start=i-1
                elif timeline.SUPPORT.search(prev) and not _ROUTINE.search(c):
                    continue
            span="".join(parts[start:i+1])
            if not _ROUTINE.search(span) or _LOCAL.search(span):
                continue
            last=i
            while last+1<len(parts):
                nxt=parts[last+1]
                continuation = re.match(r"尤其是|特别是|仅限于|主要是|特别在|主要在|比如在",nxt)
                if (_LOCAL.search(nxt) or _ROUTINE.search(nxt)
                        or not (timeline.SUPPORT.search(nxt) or continuation)):
                    break
                last+=1
            # Keep the original quote, including original delimiters. Never concatenate tokens.
            offsets=list(re.finditer("[^,，]*",raw))
            ranges=[m.span() for m in offsets if m[0]]
            if any(not p for p in parts):
                continue
            candidate=raw[ranges[start][0]:ranges[last][1]].strip()
            question=re.sub(r"(?:问问我|问我)(?:想|希望|要|需要)?(?:什么|怎么|是否)", "询问",candidate)
            if (timeline.QUESTION.search(question) or not candidate or candidate in found
                    or re.search(r"我(?:说|写)的|他说|她说|叫你复述",candidate)):
                continue
            found.append(candidate)
    return tuple(found)
