"""Conservative parsing of explicit, speaker-owned appointment changes."""
from __future__ import annotations

import re
from datetime import date, timedelta
from typing import NamedTuple

from .support import _direct_clauses


DAY = re.compile(r"今天|明天|后天|昨天|前天|(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)")
_OFFSET = {"前天": -2, "昨天": -1, "今天": 0, "明天": 1, "后天": 2}
_TOPIC = re.compile(r"面试|答辩|比赛|汇报|演出|开会|会议|作业|考试|(?<![思参])考(?!虑|察|量|验|古|证据)")
_ALL = re.compile(r"全部|所有|一切|统统|都|均")
_COUNT = re.compile(r"([一二两三四五六七八九十\d])(?:场|次|项)")
_REPORTED = re.compile(r"他|她|别人|对方|室友|朋友|同学|家人|同事|同桌|老师|同伴|妈妈|爸爸|姐姐|哥哥|弟弟|妹妹|"
                       r"听说|据说|[？?吗]|是否|可能|也许|或许|好像|不确定|假设|如果|据称|说要|说过|告诉我|转述|面试官")
_META = re.compile(r"翻译|造句|举例|写一?封|起草|文案|怎么说|什么意思|如何表达|误会|错误|假的|不属实|谣言|失实|"
                   r"不是真的|不认为|不相信|不觉得|否认|过去的|上一次的|上回的|上次的|之前的|那次的|那天的")
_NOT_DONE = re.compile(r"没|未|并非|不是|不打算|不想|不愿|不会|不能|不许|不要|不再|别|差点|考虑|打算|准备|计划|"
                       r"希望|万一|担心|建议|以为|必须|需要|恐怕|想要|想$|要$|(?<!开)会$|应该|能否|能不能|要不要|尚不|不$")
_CHANGE = re.compile(r"取消|撤销|考完|面试完|结束|改到|改期|推迟|延期|作废|已(?:经)?完成|完成了|不参加了")
_RESTORED = re.compile(r"(?:已经|又|重新|确认)?恢复(?:了|举行|进行|原定安排)|照常(?:举行|进行|举办|参加|开考)")
_CARE = r"(?:主动)?(?:关心|关怀|关注|问候|跟进|过问|追问|询问|提醒|打听|提起|提及|提(?!问|建议|醒)|问)"
_DENY = re.compile(r"(?:请勿|不要|别|不用|不必|无需|不需要|不希望|不想|不许|禁止|停止|关闭|取消|撤销)"
                   r"(?:让|你|再|继续|来|去|主动|总是|老是|提早|对|给|我|的|关于|有关|这|个|地){0,10}" + _CARE +
                   r"|(?:停止|关闭|取消|撤销).{0,18}(?:关心|关怀|关注|跟进|提醒)"
                   r"|(?:不想|不愿|不要|别)(?:再)?(?:聊|谈)(?:起)?")
_ALLOW = re.compile(r"(?:请你?|允许你?|你可以|可以|希望你|愿意让你|想让你)?(?:重新|恢复|继续|可以再|可以主动|可以开始)"
                    r"(?:让你|你|对|关于|我|的|给我|来|主动)*" + _CARE +
                    r"|(?:请你?|允许你?|你可以|希望你|想让你)主动" + _CARE +
                    r"|(?:恢复|重新开启|重新允许).{0,18}(?:关心|关怀|关注|跟进|提醒)")
_TEMP = re.compile(r"先|暂时|暂且|这次|这一?轮|本次|这会|现在|目前|一会儿?|眼下|一下|今天(?!的|那场|这场|和|与|、|以及)")
_LASTING = re.compile(r"以后|今后|从今天起|从现在起|将来|永远")
_BAD_DATE = re.compile(r"上周|下周|上个?月|下个?月|明年|去年|周[一二三四五六日天]|星期|昨晚|今晚|明晚|大后天|\d+月\d+[日号]")


class Change(NamedTuple):
    action: str
    activity: str
    due: str
    count: int | None  # None allows a collective instruction without a numerical constraint.


def due_date(token: str, today: date) -> date | None:
    try:
        return today + timedelta(days=_OFFSET[token]) if token in _OFFSET else date.fromisoformat(token)
    except (ValueError, OverflowError):
        return None


def topics(text: str) -> set[str]:
    return {"考试" if word.startswith("考") else "开会" if word == "会议" else word
            for word in _TOPIC.findall(text)}


def _action(clause: str) -> str:
    """Do not turn an abandoned plan, a negative statement or a question into an update."""
    if (_REPORTED.search(clause) or _BAD_DATE.search(clause) or _META.search(clause)
            or re.search(r"\d+\s*[-/.年]\s*\d+", DAY.sub("", clause))):
        return ""
    if re.match(r"^(?:请你?|我决定|我想)?撤销(?:上次|之前|刚才)?(?:我)?(?:要求你)?"
                r"(?:停止|禁止|不许|不要|不准|不再|别再).{0,20}(?:问|关心|关怀|跟进|提醒)", clause):
        return "unmute"
    if stop := _DENY.search(clause):
        prefix = clause[:stop.start()]
        if re.search(r"并非|不是|没有|没让|不打算|考虑|想过|从未|不希望|没说|不想|不愿", prefix):
            return ""
        if not _LASTING.search(clause) and (_TEMP.search(prefix) or "先" in stop[0]
                                             or re.match(r"不[想愿](?:再)?[聊谈]", stop[0])
                                             or re.search(r"暂时|先|一会儿?|一下", clause[stop.end():])):
            return ""
        return "mute"
    if resume := _ALLOW.search(clause):
        if _NOT_DONE.search(clause[:resume.start()]) or re.search(r"不|没|未|别|先|暂时|这次|这轮", clause):
            return ""
        return "unmute"
    change = _RESTORED.search(clause) or _CHANGE.search(clause)
    if not change or _NOT_DONE.search(clause[:change.start()]) or re.search(r"请你|替我|帮我|拜托", clause):
        return ""
    if re.search(r"^(?:了)?(?:后|就|再|才|的时间)|原因|意味着|说法|一事|消息|以后|之后|的话|怎么办|"
                 r"不一定|会怎样|之前|前夕|撤销|取消|决定", clause[change.end():]):
        return ""
    return "reinstate" if change.re is _RESTORED else "retire"


def changes(text: str, today: date):
    direct, routines = _direct_clauses(text)
    direct.extend(c for c in routines if re.match(r"^(?:我)?(?:以后|今后)", c))
    for clause in direct:
        action = _action(clause)
        if not action:
            continue
        # A destination date must never select the appointment being moved.
        subject = re.split(r"改到|推迟到|延期到", clause)[0]
        days = DAY.findall(subject)
        if any(due_date(day, today) is None for day in days):
            continue
        if len(days) > 1 and (re.search(r"或|还是|到|至", subject) or not re.search(r"和|与|以及|、", subject)):
            continue
        if not topics(subject):
            if re.search(r"这(?:个|项)待办", subject):
                yield Change(action, "待办", "", 1)
            elif action in {"mute", "unmute"} and re.search(
                r"(?:所有|全部|任何)(?:的)?(?:任务|待办|事情|安排|活动)|主动(?:关怀|关心|追问|过问|问)(?:我|了|啦|吧)*$", subject
            ):
                yield Change(action, "全部", "", None)
            continue
        # Bind dates locally in “今天的面试和明天的答辩”. An explicitly
        # coordinated date list may share one activity (“今天和明天的面试”).
        groups = [subject]
        parts = re.split(r"和|与|以及|、", subject)
        if len(parts) > 1 and all(DAY.search(part) and topics(part) for part in parts):
            groups = parts
        elif len(days) > 1 and len(topics(subject)) > 1:
            continue  # Avoid taking a Cartesian product in an ambiguous instruction.
        for group in groups:
            days = DAY.findall(group)
            if len(days) != len(set(days)):
                continue
            count = None if _ALL.search(subject) else 1
            if quantity := _COUNT.search(subject):
                word = quantity[1].replace("两", "二")
                n = int(word) if word.isdecimal() else "〇一二三四五六七八九十".index(word)
                slots = len(groups) * max(1, len(days)) * len(topics(group))
                if n < 1 or n % slots:
                    continue
                count = n // slots
            for activity in sorted(topics(group)):
                for day in days or [""]:
                    yield Change(action, activity, due_date(day, today).isoformat() if day else "", count)


def hold_this_turn(text: str) -> bool:
    return bool(_DENY.search(text) or _ALLOW.search(text) or _CHANGE.search(text) or _RESTORED.search(text)
                or re.search(r"先不|不要|暂时|暂停|等会再|稍后再|不想聊|不想谈|先放一放|换个话题|只回|只说|只回复", text))
