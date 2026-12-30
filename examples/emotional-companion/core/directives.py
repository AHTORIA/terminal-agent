"""Identify one user's reminder request before a model can propose arguments.

Only a direct request supplies authority. The time and action fields are cut
from that request independently of the tool proposal and checked again on retry.
"""
from dataclasses import dataclass
from datetime import date
import re


_TASK_PREFIX = r"(?:一下|记得)?"
_TASK_SUFFIX = r"(?:吗|吧|哦|啊|啦|好吗|可以吗|谢谢)?"


@dataclass(frozen=True)
class Reminder:
    source: str
    when: str
    task: str

    def accepts(self, when: str, task: str) -> bool:
        # Omission of a polite particle is harmless. Other omissions, especially
        # an action or negation, can reverse the meaning of a reminder.
        phrase = rf"{_TASK_PREFIX}\s*{re.escape(task)}\s*{_TASK_SUFFIX}"
        return bool(task and when and when == self.when and when not in self.task
                    and re.fullmatch(phrase, self.task))

    def tool_task(self, when: str, proposed: str) -> str | None:
        """Allow a verbatim overlap with the addressee, preserving the entire action."""
        if self.accepts(when, proposed):
            return proposed
        # The tool may copy 我 from 提醒我. Only consume it if the whole span,
        # including any intervening time, is contiguous in this very request.
        if not self.source.endswith(proposed) or not proposed.endswith(self.task):
            return None
        overlap = proposed.removesuffix(self.task).strip().removesuffix(when).strip()
        if overlap in ("我", "提醒我") and self.accepts(when, self.task):
            return self.task
        return None


# A day, part of day and clock are optional individually. A match with none of
# them is not a time. Never use a substring of "下周二" or "明早08:00".
_DIGITS = "〇零一二三四五六七八九十两"
_NUMBER = rf"(?:\d+|[{_DIGITS}]+)"
_DURATION = re.compile(rf"(?:{_NUMBER}(?:分钟|小时|天)|半小时)(?:以|之)?后")
_TIME = re.compile(
    rf"(?<![\d{_DIGITS}])"  # Do not restart a clock search inside a numeral.
    r"(?P<day>\d{4}-\d{2}-\d{2}|今天|明天|后天|[今明后][早晚]|(?:本|这|下下?)?(?:周|星期)[一二三四五六日天])?\s*"
    r"(?P<period>凌晨|清晨|早上|上午|中午|下午|傍晚|晚上|夜间)?\s*"
    rf"(?:(?P<h>\d+)[:：](?P<m>\d+)|(?P<hour>{_NUMBER})[点时]钟?"
    rf"(?:(?P<half>半)|(?P<minute>{_NUMBER})分|(?P<short>\d\d)(?!\d))?)?"
    r"(?P<modifier>之前|之后|左右|前|后|整)?"
)
_POLITE = r"(?:请你?|麻烦你?|帮我|给我|帮忙|记得)"
_LEAD = re.compile(
    rf"^(?:(?:{_POLITE}|现在|那就|改成|改为|顺便|再|我想(?:(?:让|请)你)?|你?(?:可以|能不能|能否|能))\s*)*"
)
_SET = r"设(?:置)?(?:一个|个)?"
_MARKER = re.compile(rf"提醒我(?!们|的)|{_SET}提醒")
_WRAPPED = re.compile(rf"{_MARKER.pattern}|{_SET}(?P<slot>.+)的提醒$")
_QUESTION = re.compile(r"几点|几号|哪天|什么时候|何时|在哪(?:[个里儿]|$)|哪家|谁|什么|(?:了|过|还在)吗$")
# 我 can be a possessive. A different recipient isn't a supported action.
_OTHER_RECIPIENT = re.compile(r"^(?:家[人里]?|同[事学]|朋友|父亲|母亲|[爸妈哥姐弟妹])")
_PAUSE = r"(?:还是|那就|然后|其实)?(?:请你?)?(?:现在|暂时|目前)?(?:先)?"
_ABORT = re.compile(_PAUSE + r"(?:算了(?:不用)?|不用了|不要了)(?:了|吧)?")
_CANCEL = r"(?:取消|撤销|撤回)"
_NEGATIVE = r"(?:别|不用|不要|无需|不必)(?:再)?"
_WITHDRAW = re.compile(
    _PAUSE + rf"(?:算了)?(?:{_CANCEL}(?:刚才的|刚刚的|这个|这条)?提醒"
    rf"|{_NEGATIVE}(?:(?:设(?:置)?(?:这个|这条)?|给我)?提醒我?|设(?:置)?了)"
    r"|不(?:再)?提醒我?了|我?不想(?:再)?被提醒)(?:了|吧)?"
)
_QUOTED = re.compile(r"""“[^”]*”|「[^」]*」|『[^』]*』|‘[^’]*’|"[^"]*"|'[^']*'""")
_CLAUSE = re.compile(r"[^，,]+")
_CHANGE = re.compile(r"(?:还是|那就|请)?(?:提醒(?:时间)?)?(?:改到|改为|改成|换到|调整到)")
_CORRECTION = re.compile(r"(?:不|不对|说错了|算了改.+)$")
_REPORT = re.compile(r"(?:说过?|(?<!请)问|转达|发来|告诉我|让我)[：:]?\s*[，,]")
_WORDING = re.compile(r"(?:怎么|怎样|如何|帮我|替我)[^，,。！？!?；;\n]*(?:回|答|写|说)")
_MUSIC = re.compile(
    r"(?:现在)?(?:我?想要?)?(?:(?:播放|放|播|听听?)(?:一?[点段首个些])?(?:轻|(?:舒缓|放松)的?)?(?:歌|音乐|曲子?)|来一?首歌)"
    r"(?:给我听|听听)?(?:吧|吗|好吗|可以吗|放松一下)?"
)
_STOP_MUSIC = re.compile(_PAUSE + r"(?:算了)?(?:别|不用|不要)(?:再)?(?:播|播放|放)(?:音乐|歌)?(?:了|吧)?")


def _has_time(match: re.Match[str]) -> bool:
    return bool(match["day"] or match["period"] or match["h"] or match["hour"])


def _number(value: str) -> int | None:
    """Read a bounded clock field, including Chinese tens."""
    if len(value) > 3:
        return None
    value = value.translate(str.maketrans("〇零一二三四五六七八九两", "001234567892"))
    tens, sep, units = value.partition("十")
    if not sep:
        return int(value) if len(value) <= 2 else None
    if len(tens) > 1 or len(units) > 1 or units == "十":
        return None
    return 10 * int(tens or 1) + int(units or 0)


def _clock(match: re.Match[str], period: str = "") -> tuple[int, int] | None:
    hour = _number(match["h"] or match["hour"] or "0")
    minutes = match["m"] or match["minute"] or match["short"] or "0"
    minute = 30 if match["half"] else _number(minutes)
    if (match["m"] and len(minutes) != 2) or hour is None or minute is None or hour > 23 or minute > 59:
        return None
    if 0 < hour < 12 and period in ("下午", "傍晚", "晚上", "夜间"):
        hour += 12
    elif hour == 12 and period in ("凌晨", "晚上", "夜间"):
        hour = 0
    return hour, minute


def _split_time(text: str) -> tuple[str, str]:
    """Empty time with consumed text means an invalid time, so ask for clarification."""
    relative = _DURATION.match(text)
    if relative:
        return relative[0], text[relative.end():].strip()
    match = _TIME.match(text)
    if not _has_time(match):
        return "", text
    tail = text[match.end():].strip()
    day = match["day"] or ""
    if "-" in day:
        try:
            date.fromisoformat(day)
        except ValueError:
            return "", tail
    if _clock(match) is None:
        return "", tail
    return match[0].strip(), tail


def mask_quotes(text: str, *, boundary: bool = False) -> str:
    """Preserve offsets for extraction. Start a new clause after quotes in a report."""
    if boundary:
        return _QUOTED.sub("。", text)
    return _QUOTED.sub(lambda m: "·" * len(m[0]), text)


def _find_marker(clause: str) -> re.Match[str] | None:
    # Do not scan for the closing suffix repeatedly on every occurrence of 设.
    return (_WRAPPED if clause.endswith("的提醒") else _MARKER).search(clause)


def _parse(source: str, previous: str) -> Reminder | None:
    if "提醒" not in source:
        return None
    addressed = source.removeprefix("你")
    clause = _LEAD.sub("", addressed, count=1)
    marker = _find_marker(clause)
    if not marker:
        return None
    before = re.sub(r"^[在到于]", "", clause[:marker.start()]).strip()
    body = (marker.groupdict().get("slot") or clause[marker.end():]).strip(" \t：:，,")
    # The directive has a time slot, not a free-form speaker or narration slot.
    # In "请明天提醒我取消订阅", 取消 belongs to the task, not the authorization.
    if "提醒" not in mask_quotes(source) or (marker[0] == "提醒我" and _OTHER_RECIPIENT.match(body)):
        return None
    # With an explicit request and a leading time, a question can be part of
    # the job (“请在八点提醒我核对航班是几点”). A past-tense query cannot.
    if _QUESTION.search(mask_quotes(body)) and (
            not before or clause == addressed or body.endswith(("了吗", "过吗"))):
        return None
    if not before and previous:
        candidate = _LEAD.sub("", previous, count=1).lstrip("在到于")
        _, remaining = _split_time(candidate)
        if candidate and not remaining:
            before, source = candidate, previous + "，" + source
    if before:
        when, extra = _split_time(before)
        if extra == before:
            return None
        if extra and not re.fullmatch(_POLITE, extra):
            if not re.match(r"(?:或|和|与|到|至)", extra):
                return None
            when = ""
    else:
        payload = re.sub(r"^(?:一下)?\s*[在到于]?\s*", "", body)
        when, body = _split_time(payload)
        # “提醒我明天的会议时间吗” asks for information. The date
        # qualifies the event, not a new instruction to schedule it.
        if marker[0] == "提醒我" and when and (
                re.match(r"(?:会不会|有没有|是否|是不是|要不要|能不能|可不可以)", body)
                or re.fullmatch(r"的.+(?:时间|日期|地点|地址)(?:吗|呢|呀)?", body)):
            return None
        if body == payload and marker[0] == "提醒我":
            # An embedded clock may belong to an event (“暂停明天08:00发货”).
            # Keep the whole action, never let an intervening verb become the time.
            clocks = [m for m in _TIME.finditer(payload) if m["h"] or (m["day"] and m["hour"])]
            if len(clocks) != 1:
                return None
            when, _ = _split_time(clocks[0][0].strip())
        if re.match(r"^(?:或|和|与|到|至)", body) and _split_time(body.lstrip("或者和与到至"))[0]:
            when = ""
    if re.fullmatch(rf"{_TASK_PREFIX}\s*{_TASK_SUFFIX}", body):
        body = ""
    return Reminder(source, when, body)


@dataclass(frozen=True)
class _Withdrawal:
    when: str = ""
    task: str = ""
    all_tools: bool = False
    invalid: bool = False

    def matches(self, item: Reminder) -> bool | None:
        """None means we need clarification before acting on any candidate."""
        if self.invalid:
            return None
        if self.task and not item.accepts(item.when, self.task):
            return False
        return _matches_time(item.when, self.when)


def _withdrawal(clause: str) -> _Withdrawal | None:
    """Use the same scope for routing, fact filtering and local acknowledgement."""
    compact = re.sub(r"\s+", "", clause)
    if _ABORT.fullmatch(compact):
        return _Withdrawal(all_tools=True)
    if _WITHDRAW.fullmatch(compact):
        return _Withdrawal()
    if "提醒" not in clause:
        return None
    command = re.sub("^" + _PAUSE, "", clause, count=1).removesuffix("吧").removesuffix("了").strip()
    lead, marker, task = command.partition("提醒我")
    slot = ""
    if marker:
        # The veto must govern the reminder itself. “提醒我取消…” is an action.
        veto = re.search(_NEGATIVE, lead)
        if not veto:
            return None
        slot = (lead[:veto.start()] + lead[veto.end():]).strip().removeprefix("在").strip()
        task = task.strip()
    else:
        cancelled = (re.fullmatch(rf"{_CANCEL}(.+?)(?:的|那个|这个)?提醒", command)
                     or re.fullmatch(rf"(.+?)(?:的|那个|这个)?提醒{_CANCEL}", command)
                     or re.fullmatch(rf"(.+?){_CANCEL}提醒", command))
        if not cancelled:
            return None
        task = cancelled[1].strip()
    if slot:
        when, rest = _split_time(slot)
        if rest:
            return None
        if not when:
            return _Withdrawal(invalid=True)
    else:
        when, rest = _split_time(task)
        # Never let an invalid date or clock turn into an unscoped withdrawal.
        if not when and rest != task:
            return _Withdrawal(invalid=True)
        task = rest
    return _Withdrawal(when, "" if task in ("这件事", "这个", "这件事情") else task)


def _date_period(match: re.Match[str]) -> tuple[str, str]:
    day, period = match["day"] or "", match["period"] or ""
    if day.endswith(("早", "晚")):
        return day[0] + "天", period or day[1] + "上"
    return day, period


def _matches_time(when: str, target: str) -> bool | None:
    """A veto may omit details. Every supplied field must match as a unit."""
    if not target or target == when:
        return True
    slot, veto = _TIME.fullmatch(when), _TIME.fullmatch(target)
    if not slot or not veto:  # Relative durations require an exact match.
        return False
    day, period = _date_period(slot)
    target_day, target_period = _date_period(veto)
    if target_day and target_day != day:
        return False
    if veto["modifier"] and veto["modifier"] != slot["modifier"]:
        return False
    if not (veto["h"] or veto["hour"]):
        # Avoid guessing which exact clocks a broad period like 明早 covers.
        if target_period and not period and (slot["h"] or slot["hour"]):
            return None
        return not target_period or target_period == period
    if not (slot["h"] or slot["hour"]):
        return False
    if target_period and target_period != period and (period or not slot["h"]):
        return False
    # A bare 三点 can refer back to 下午三点. An explicit 03:00 cannot.
    if veto["hour"] and not target_period:
        target_period = period
    return _clock(veto, target_period) == _clock(slot, period)


def _play_now(clause: str) -> bool:
    if _MUSIC.fullmatch(_LEAD.sub("", clause, count=1)):
        return True
    # Unpunctuated context can precede a first-person wish. Do not search
    # arbitrary substrings, including a reminder's action or reported speech.
    context, subject, wish = clause.rpartition("我想")
    if not subject or not context or not _MUSIC.fullmatch(wish):
        return False
    # Allow a present-state preface, not an open-ended list of speakers.
    return bool(re.fullmatch(r"(?:今天|现在|此刻|这会儿)?我?(?:(?:感觉|觉得)?"
                             r"(?:有点|有些|很|挺|好|太|真|特别)[\u4e00-\u9fff]+)?", context))


def requests(text: str) -> dict[str, list[Reminder]]:
    """Read directives in order. A reminder task isn't a second command to play music now."""
    selected: dict[str, list[Reminder]] = {}
    visible = mask_quotes(text)
    for sentence in re.finditer(r"[^。！？!?；;\n]+", visible):
        if re.search(r"假如|如果|举例|比如说", sentence[0]) or reported_speech(sentence[0]):
            continue
        previous = ""
        for match in _CLAUSE.finditer(visible, sentence.start(), sentence.end()):
            clause = text[match.start():match.end()].strip()
            plain = match[0].strip()
            if veto := _withdrawal(plain):
                if veto.all_tools:
                    selected.clear()
                elif "set_reminder" in selected:
                    pending = selected["set_reminder"]
                    decisions = [veto.matches(item) for item in pending]
                    if None in decisions:
                        pending.clear()  # ask for clarification, like an incomplete replacement
                    elif all(decisions):
                        selected.pop("set_reminder")
                    else:
                        selected["set_reminder"] = [r for r, drop in zip(pending, decisions) if not drop]
            elif _STOP_MUSIC.fullmatch(plain):
                selected.pop("play_music", None)
            else:
                candidate = clause
                pending = selected.get("set_reminder")
                change = _CHANGE.match(plain)
                if pending and len(pending) == 1 and (change or _CORRECTION.fullmatch(plain)):
                    # An incomplete replacement is a clarification request.
                    # Never fall back to the superseded time or mix two requests.
                    pending.clear()
                    candidate = clause[change.end():].strip() if change else ""
                    previous = ""
                if (pending and not pending[-1].task and pending[-1].source == previous
                        and _split_time(plain)[1] != plain and "提醒" not in plain):
                    candidate = pending.pop().source + "，" + clause
                request = _parse(candidate, previous)
                if request:
                    selected.setdefault("set_reminder", []).append(request)
                elif _play_now(plain):
                    selected.setdefault("play_music", [])
            previous = plain
    return selected


def reported_speech(text: str) -> bool:
    return bool(_REPORT.search(text))


def asks_for_wording(text: str) -> bool:
    return "提醒" in text and bool(_WORDING.search(mask_quotes(text)))


def wording_time(text: str) -> str:
    """A single reported time is usable in a proposed reply, not as a personal fact."""
    if not asks_for_wording(text):
        return ""
    visible = mask_quotes(text)
    sources = [m[0][1:-1] for m in _QUOTED.finditer(text)]
    sources.extend(text[m.end():] for m in _REPORT.finditer(visible))
    parts = (re.split(r"[，,。！？!?；;\n]", s, maxsplit=1)[0].strip() for s in sources)
    items = [item for part in parts if (item := _parse(part, ""))]
    return items[0].when if len(items) == 1 and items[0].task else ""


def mask_copied_time(draft: str, when: str) -> str:
    """Exclude only a whole, quoted copy from the unsupported-time check."""
    if not when:
        return draft
    chars = list(draft)
    for quote in _QUOTED.finditer(draft):
        if not draft[:quote.start()].rstrip().endswith(("：", ":")):
            continue
        for match in _TIME.finditer(draft, quote.start() + 1, quote.end() - 1):
            if match[0].strip() == when:
                chars[match.start():match.end()] = " " * len(match[0])
    return "".join(chars)


def without_reminder_requests(text: str) -> str:
    """Scope memory to assertions, including when a command was declined or corrected.

    A user can ask to be reminded of somebody else's interview. Neither a tool
    proposal nor a committed receipt establishes that the user has an interview.
    Preserve punctuation so unrelated statements cannot be joined across a gap.
    """
    parts = re.split(r"([，,。！？!?；;\n])", text)
    pending = False
    for i in range(0, len(parts), 2):
        clause = parts[i].strip()
        marker = _find_marker(clause)
        if marker and (marker[0] != "提醒我" or not _LEAD.sub("", clause[:marker.start()], count=1)
                       or any(_has_time(m) for m in _TIME.finditer(clause)) or _DURATION.search(clause)):
            # Include a standalone adjacent time or the body of “设个提醒，…”,
            # never a different assertion such as “我明天考试，提醒我…”.
            for j in (i - 2, i + 2):
                if not 0 <= j < len(parts) or parts[(i + j) // 2] not in "，,":
                    continue
                neighbor = _LEAD.sub("", parts[j].strip(), count=1)
                _, rest = _split_time(neighbor)
                if neighbor and (not rest or (j > i and rest != neighbor and clause.endswith("提醒"))):
                    parts[j] = ""
            pending = True
            parts[i] = ""
        elif (veto := _withdrawal(clause)) and (pending or not veto.all_tools):
            parts[i] = ""
        elif pending and _CHANGE.match(clause) and _split_time(_CHANGE.sub("", clause, count=1))[0]:
            parts[i] = ""
        elif clause and i and parts[i - 1] not in "，,":
            pending = False
    return "".join(parts)


def withdrawn_reminder_reply(text: str) -> str | None:
    """Local response only for an unambiguous withdrawal with no other request."""
    if "提醒" not in text or re.search(r"[?？]", text):
        return None
    parts = [part.strip() for part in re.split(r"[，,。！!；;\n]", text) if part.strip()]
    if len(parts) < 2 or not (item := _parse(parts[0], "")):
        return None
    for part in parts[1:]:
        veto = _withdrawal(part)
        if not veto or not veto.matches(item):
            return None
    if not requests(text):
        return "好的，本次不设置提醒。"
    return None
