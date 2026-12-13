"""Resolve a Chinese date constraint once, before retrieval or replacement.

A missing date is distinct from an invalid one. No fuzzy nearest-date match is
allowed when replacing a quote. Calendar strings sort only after validation.
"""
from __future__ import annotations

from datetime import date, timedelta
import re
import unicodedata

_NUM = r"[一二两三四五六七八九十廿\d]"
_DAY = rf"{_NUM}{{1,3}}"
# Keep DATE's year, month, day groups for the manual-edit contract. Avoid
# interpreting a reply length such as 10-20字 as a date.
DATE = re.compile(
    rf"(?<!{_NUM})(?:(\d{{4}})[-年/])?({_DAY})(?:月|(?<=\d)[-/](?=\d{{1,2}}"
    rf"(?![\d字句页分岁次段行分钟时人点个项公里万年周场])))(?:({_DAY})(?:[日号]|(?!{_NUM}|天)))?(?!\d)"
)
_YEAR = {"前年": -2, "去年": -1, "今年": 0, "明年": 1, "后年": 2}
_DAYS = {"大前天": -3, "前天": -2, "前晚": -2, "昨天": -1, "昨日": -1, "昨晚": -1,
         "今天": 0, "今日": 0, "今晚": 0, "明天": 1, "明日": 1, "明晚": 1,
         "后天": 2, "大后天": 3}
_MONTH = re.compile(rf"(上上?|下下?|本|这)个?月(?:({_DAY})[日号])?")
_OFFSET = re.compile(rf"(?<!{_NUM})({_DAY})个?(天|日|周|星期|礼拜|月)(?:之|以)?(前|后)")
_WEEKDAY = re.compile(r"(上上?|下下?|本|这)个?(?:周|星期|礼拜)([一二三四五六日天1-7])")
_DATE_WORD = re.compile(r"大前天|大后天|前天|后天|前晚|昨天|昨日|昨晚|今天|今日|今晚|明天|明日|明晚")
_PERIOD = re.compile(r"^\s*(?:到|至|—|-|~)\s*(?:(?:前年|去年|今年|明年|后年)的?)?\s*$")
_TITLE = re.compile(r"《[^《》\n]+》")
_NUMERIC_YEAR = re.compile(r"(?<!\d)(\d{4})年|前年|去年|今年|明年|后年")
_YEAR_DIGITS = str.maketrans("〇零一二三四五六七八九", "00123456789")
_DAY_TAIL = re.compile(rf"\s*(到|至|—|-|~|和|与|或|、|以及|及)\s*({_DAY})(?:[日号](?!楼|房|线)|(?=$|[ ,。!?、;我的住说提去]))")
_OPEN_END = re.compile(r"^\s*(?:[之以]?[前后]|起|到现在|至今|开始|为止)")
_UNBOUND_DAY = re.compile(rf"(?:^|[，,。；;、\s]|我|于|在|从|到|至|和|与|或){_DAY}[号日](?!线|楼|房)")
_MAYBE_DECIMAL = re.compile(r"(?<!\d)\d{1,2}\.\d{1,2}(?!\d)")
_PLAN = re.compile(r"计划|打算|准备|安排|预计|预定|定于|定在|将于|将要|即将|未来")
_FUTURE_DATE = re.compile(rf"(?<!原)(?:{_PLAN.pattern})(?:在|于|到)?\s*$")
_RISK = re.compile(
    r"前年|去年|今年|明年|后年|\d{4}年|(?:周|星期|礼拜)[末一二三四五六日天1-7]|星期"
    r"|上个?月|下个?月|几[天日周]|前几|前一|前段|前些|那(?:时|天|回|次|年|月|周|晚|会)|当时|早先|先前|从前"
    r"|过去|曾经|原先|原来|之前|以前|上次|上回|最近|近日|前阵|某天|第.{1,6}次|最早|最初"
    r"|(?:天|日|周|年|个月|小时|分钟)前|月[初中末底]|旬|左右|大约|大概|约莫|先后|期间|一阵子"
    r"|(?:上|下|本|这|那|前)(?:几|个|一|两|个多|个半)?(?:季度|学年|学期|礼拜|月|年|周|阵|季|届|次|回|晚|天)"
    r"|(?:春|夏|秋|冬)(?:季|天)|早上|中午|下午|晚上|凌晨|清晨|傍晚"
    r"|[零一二两三四五六七八九十几多\d]+(?:个)?(?:月|年|天|日|周|星期|小时)|早前|某次|那阵|前一阵|年[初中底末]"
)
_SPEECH = re.compile(
    r"说过|说的|说起|我说(?!错)|提(?:到|过|起)|讲(?:到|过|起)|告诉(?:过)?你|聊过|原话|记录|陈述|聊天|发言"
)
_HAPPENED = re.compile(r"按(?:事情|事件|实际|活动|当时|日期){0,3}(?:发生|经历)|发生的(?:时间|日期|顺序|先后)|事件日期")
_UNSUPPORTED = re.compile(r"大大[前后]天|上上上个?月|下下下个?月|月[上中下]旬|月(?:初|末|底)")


def number(s: str) -> int:
    if not s or len(s) > 4:
        raise ValueError("Unsupported date number")
    if s.isdecimal():
        return int(s)
    s = s.replace("两", "二").replace("廿", "二十")
    digits = "〇一二三四五六七八九"
    if re.fullmatch(r"[一二三四五六七八九]?十[一二三四五六七八九]?", s):
        left, right = s.split("十")
        return (10 * (digits.index(left) if left else 1)) + (digits.index(right) if right else 0)
    if len(s) == 1:
        return digits.index(s)
    raise ValueError("Malformed date number")


def valid(value: str, *, month: bool = True) -> bool:
    if month and len(value) == 7:
        value += "-01"
    try:
        return len(value) == 10 and date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def _canonical(text: str) -> str:
    """Normalize a parsing copy only. All database quotes keep their spelling."""
    text = unicodedata.normalize("NFKC", _TITLE.sub(" ", text))
    text = re.sub(r"(?<=[\d年月./-])\s+(?=[\d年月日号./-])", "", text)
    text = re.sub(r"[零〇一二三四五六七八九]{4}(?=年)", lambda m: m[0].translate(_YEAR_DIGITS), text)
    text = re.sub(r"(?<!\d)(\d{4})\.(\d{1,2})\.(\d{1,2})(?!\d)", r"\1-\2-\3", text)
    return re.sub(r"(?<!\d)(\d{4})[-/](\d{2})(?![\d./-])", r"\1年\2月", text)


def axis(text: str) -> str:
    """A question about what was said is ordered by disclosure, not event."""
    if _HAPPENED.search(text):
        return "event_on"
    text = _canonical(text)
    hits = list(_matches(text))
    if hits:
        # Bind a date to its clause. A request for a quote in the following
        # sentence does not change when the user says the event happened.
        right = text[hits[-1].end():].lstrip(" ,，:：")
        clause = re.split(r"[。！？!?;\n]", right, maxsplit=1)[0]
        if re.match(r"(?:我)?(?:跟你|向你|对你|曾经|曾)?(?:说|讲|提到|告诉)", clause):
            return "recorded_on"
        if clause:
            text = clause
    return "recorded_on" if _SPEECH.search(text) else "event_on"


def asks_plan(text: str) -> bool:
    return bool(_PLAN.search(_TITLE.sub(" ", text)))


def planned(kind: str, event: str, recorded: str) -> bool:
    """A report about a later date cannot itself confirm that the change happened."""
    return bool(kind in {"fact", "emotion"} and recorded and event > recorded)


def _month(today: date, offset: int, day: str | None = None) -> str:
    year, zero_month = divmod(today.year * 12 + today.month - 1 + offset, 12)
    value = date(year, zero_month + 1, number(day) if day else 1)
    return value.isoformat() if day else value.isoformat()[:7]


def _year(m: re.Match, text: str, today: date) -> int | None:
    if m.re is not DATE:
        return None
    prefix = text[:m.start()].rstrip().removesuffix("的")
    relative = next((k for k in _YEAR if prefix.endswith(k)), None)
    if relative and m[1]:
        raise ValueError("Conflicting year references")
    if relative:
        return today.year + _YEAR[relative]
    return int(m[1]) if m[1] else None


def _resolve(m: re.Match, text: str, today: date, year: int | None = None) -> str:
    if m.re is DATE:
        value = _year(m, text, today) if year is None else year
        mo, d = number(m[2]), number(m[3]) if m[3] else 1
        day = m[3]
        # Use the most recent occurrence unless a forward-looking phrase
        # governs the date. A *later* word such as "plan" might just be the
        # subject of a past report. Tasks use their own authoritative dates.
        if value is not None:
            y = value
        elif _FUTURE_DATE.search(text[:m.start()]):
            y = today.year + ((mo, d if day else 31) < (today.month, today.day))
        else:
            y = today.year - ((mo, d) > (today.month, today.day))
        return date(y, mo, d).isoformat()[:10 if day else 7]
    if m.re is _MONTH:
        return _month(today, m[1].count("下") - m[1].count("上"), m[2])
    if m.re is _WEEKDAY:
        index = 6 if m[2] in "日天" else number(m[2]) - 1
        delta = 7 * (m[1].count("下") - m[1].count("上")) + index - today.weekday()
    elif m.re is _OFFSET:
        n = number(m[1]) * (1 if m[3] == "后" else -1)
        if m[2] == "月":
            return _month(today, n)
        delta = n if m[2] in ("日", "天") else 7 * n
    else:
        delta = _DAYS[m[0]]
    return (today + timedelta(days=delta)).isoformat()


def _matches(text: str):
    # Prefer the longest expression at a given position. Never interpret a
    # suffix of an already matched phrase as an additional time constraint.
    hits = [m for rule in (DATE, _MONTH, _WEEKDAY, _OFFSET, _DATE_WORD) for m in rule.finditer(text)]
    end = 0
    for m in sorted(hits, key=lambda x: (x.start(), -x.end())):
        if m.start() >= end:
            yield m
            end = m.end()


def _interval(a: re.Match, b: re.Match, text: str, today: date):
    if a.re is not DATE or b.re is not DATE:
        return _resolve(a, text, today), _resolve(b, text, today)
    left, right = _year(a, text, today), _year(b, text, today)
    crosses = number(a[2]) > number(b[2])
    # An explicit year on just one side also anchors the other endpoint.
    if left is None and right is not None:
        left = right - crosses
    start = _resolve(a, text, today, left)
    if right is None:
        right = int(start[:4]) + crosses
    return start, _resolve(b, text, today, right)


def range_question(text: str) -> bool:
    """Identify a range in a question after the query window was validated."""
    text = _canonical(text)
    hits = list(_matches(text))
    if len(hits) == 2:
        return bool(_PERIOD.match(text[hits[0].end():hits[1].start()]))
    return len(hits) == 1 and bool(_DAY_TAIL.match(text[hits[0].end():]))


def bounds(text: str, today: date) -> tuple[str, str]:
    """(prefix, '') or (start, end), ('', '') if absent, ('invalid', '') on ambiguity."""
    text = _canonical(text)
    if _UNSUPPORTED.search(text):
        return "invalid", ""
    hits = list(_matches(text))
    if not hits:
        years = list(_NUMERIC_YEAR.finditer(text))
        if len(years) == 1:
            y = int(years[0][1]) if years[0][1] else today.year + _YEAR[years[0][0]]
            if 1 <= y <= 9999:
                return f"{y:04d}", ""
        return ("invalid" if years else ""), ""
    try:
        if len(hits) == 1:
            start = _resolve(hits[0], text, today)
            tail = text[hits[0].end():]
            if extra := _DAY_TAIL.match(tail):
                if (extra[1] not in {"到", "至", "—", "-", "~"} or len(start) != 10
                        or _DAY_TAIL.search(tail[extra.end():])):
                    return "invalid", ""
                end = date.fromisoformat(start).replace(day=number(extra[2])).isoformat()
                return (start, end) if end >= start else ("invalid", "")
            return start, ""
        if len(hits) == 2 and _PERIOD.match(text[hits[0].end():hits[1].start()]):
            start, end = _interval(*hits, text, today)
            if start <= end + "\uffff":
                return start, end
    except (ValueError, OverflowError):
        pass
    return "invalid", ""


def time_window(text: str, today: date) -> str:
    """Compatibility API for single dates. A range cannot identify one edit."""
    first, second = bounds(text, today)
    return "invalid" if second or len(first) == 4 else first


def uncertain_correction(text: str, window: str) -> bool:
    text = _canonical(text)
    if window == "invalid" or _MAYBE_DECIMAL.search(text):
        return True
    if not window:
        return bool(_RISK.search(text) or _UNBOUND_DAY.search(text))
    match = next(_matches(text), None)
    if match is None:
        return True
    before, after = text[:match.start()], text[match.end():]
    if _OPEN_END.match(after) or _UNBOUND_DAY.search(before + " " + after):
        return True
    if match.re is DATE:
        before = re.sub(r"(?:前年|去年|今年|明年|后年)的?\s*$", "", before)
    # "我在1月10日说过……我当时……" has an explicit anchor for 当时.
    if axis(text) == "recorded_on":
        after = re.sub(r"当时|那时|那天", "", after)
    return bool(_RISK.search(before + " " + after))
