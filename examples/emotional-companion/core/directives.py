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


# A day, part of day and clock are optional individually. A match with none of
# them is not a time. Never use a substring of "下周二" or "明早08:00".
_DIGITS = "〇零一二三四五六七八九十两"
_NUMBER = rf"(?:\d+|[{_DIGITS}]+)"
_DURATION = re.compile(rf"(?:{_NUMBER}(?:分钟|小时|天)|半小时)(?:以|之)?后")
_TIME = re.compile(
    rf"(?<![\d{_DIGITS}])"  # Do not restart a clock search inside a numeral.
    r"(?P<day>\d{4}-\d{2}-\d{2}|今天|明天|后天|[今明后][早晚]|(?:本|这|下下?)?(?:周|星期)[一二三四五六日天])?\s*"
    r"(?P<period>凌晨|清晨|早上|上午|中午|下午|傍晚|晚上|夜间)?\s*"
    rf"(?:(?P<h>\d+)[:：](?P<m>\d+)|(?P<hour>{_NUMBER})[点时]钟?(?:半|(?P<minute>{_NUMBER})分|(?P<short>\d\d)(?!\d))?)?"
    r"(?:之前|之后|左右|前|后|整)?"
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
_WITHDRAW = re.compile(
    _PAUSE + r"(?:算了(?:不用)?|不用了|不要了|(?:取消|撤销|撤回)(?:刚才的|刚刚的|这个|这条)?提醒"
    r"|(?:别|不用|不要|无需|不必)(?:再)?(?:设(?:置)?(?:这个|这条)?|给我)?提醒我?)(?:了|吧)?"
)
_QUOTED = re.compile(r"""“[^”]*”|「[^」]*」|『[^』]*』|‘[^’]*’|"[^"]*"|'[^']*'""")
_CLAUSE = re.compile(r"[^，,]+")
_CHANGE = re.compile(r"(?:还是|那就|请)?(?:改到|改为|改成|换到|调整到)")
_CORRECTION = re.compile(r"(?:不|不对|说错了|算了改.+)$")
_REPORT = re.compile(r"(?:说过?|(?<!请)问|转达|发来|告诉我|让我)[：:]?\s*[，,]")
_WORDING = re.compile(r"(?:怎么|怎样|如何|帮我|替我)[^，,。！？!?；;\n]*(?:回|答|写|说)")
_MUSIC = re.compile(
    r"(?:现在)?(?:我?想要?)?(?:(?:播放|放|播|听听?)(?:一?[点段首个些])?(?:轻|(?:舒缓|放松)的?)?(?:歌|音乐|曲子?)|来一?首歌)"
    r"(?:给我听|听听)?(?:吧|吗|好吗|可以吗|放松一下)?"
)
_STOP_MUSIC = re.compile(_PAUSE + r"(?:算了)?(?:别|不用|不要)(?:再)?(?:播|播放|放)(?:音乐|歌)?(?:了|吧)?")


def _in_range(value: str | None, maximum: int) -> bool:
    if not value:
        return True
    if value.isdecimal():
        return len(value) <= 2 and int(value) <= maximum
    value = value.translate(str.maketrans("〇零一二三四五六七八九两", "001234567892"))
    tens, sep, units = value.partition("十")
    if not sep:
        return len(value) <= 2 and int(value) <= maximum
    return (len(tens) <= 1 and len(units) <= 1 and units != "十"
            and 10 * int(tens or 1) + int(units or 0) <= maximum)


def _split_time(text: str) -> tuple[str, str]:
    """Empty time with consumed text means an invalid time, so ask for clarification."""
    relative = _DURATION.match(text)
    if relative:
        return relative[0], text[relative.end():].strip()
    match = _TIME.match(text)
    if not any(match.groups()):
        return "", text
    tail = text[match.end():].strip()
    day = match["day"] or ""
    if "-" in day:
        try:
            date.fromisoformat(day)
        except ValueError:
            return "", tail
    if ((match["m"] and len(match["m"]) != 2)
            or not _in_range(match["h"] or match["hour"], 23)
            or not _in_range(match["m"] or match["minute"] or match["short"], 59)):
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


def _withdrawal_target(clause: str) -> tuple[str, str] | None:
    """Read an optional time and/or action from an explicit, scoped veto."""
    if "提醒" not in clause:
        return None
    command = re.sub("^" + _PAUSE, "", clause, count=1).removesuffix("了").strip()
    cancelled = re.fullmatch(r"(?:取消|撤销|撤回)(.+?)的?提醒", command)
    if cancelled:
        return _split_time(cancelled[1].strip())
    lead, marker, task = command.partition("提醒我")
    if not marker:
        return None
    # The veto must govern the reminder itself. “提醒我别…” is an action.
    veto = re.search(r"(?:别|不用|不要|无需|不必)(?:再)?", lead)
    if not veto:
        return None
    slot = (lead[:veto.start()] + lead[veto.end():]).strip().removeprefix("在")
    when, rest = _split_time(slot)
    if rest or (slot and not when):
        return None
    task = task.strip()
    if not when:
        when, task = _split_time(task)
    return when, "" if task in ("这件事", "这个", "这件事情") else task


def _matches_veto(item: Reminder, target: tuple[str, str]) -> bool:
    def clock(value: str) -> str:
        return re.sub(r"(?<!\d)0(?=\d:)", "", value.replace("：", ":"))

    when, task = target
    return ((not when or clock(when) == clock(item.when))
            and (not task or item.accepts(item.when, task)))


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
            if _WITHDRAW.fullmatch(re.sub(r"\s+", "", plain)):
                if "提醒" in plain:
                    selected.pop("set_reminder", None)
                else:
                    selected.clear()  # “算了” without an object withdraws the pending request.
            elif selected.get("set_reminder") and (target := _withdrawal_target(plain)):
                kept = [item for item in selected["set_reminder"] if not _matches_veto(item, target)]
                if kept:
                    selected["set_reminder"] = kept
                else:
                    selected.pop("set_reminder")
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
                       or any(any(m.groups()) for m in _TIME.finditer(clause)) or _DURATION.search(clause)):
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
        elif "提醒" in clause and (_WITHDRAW.fullmatch(re.sub(r"\s+", "", clause))
                                 or _withdrawal_target(clause) is not None):
            # A withdrawal is a tool instruction too, even at the start of a
            # sentence or when a different reminder survives the cancellation.
            parts[i] = ""
        elif pending and (_WITHDRAW.fullmatch(clause)
                          or (_CHANGE.match(clause) and _split_time(_CHANGE.sub("", clause, count=1))[0])):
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
        if _WITHDRAW.fullmatch(re.sub(r"\s+", "", part)):
            continue
        target = _withdrawal_target(part)
        if not target or not _matches_veto(item, target):
            return None
    if not requests(text):
        return "好的，本次不设置提醒。"
    return None
