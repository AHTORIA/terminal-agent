"""Check current venue claims for a project explicitly named with 《》."""

import re

from pydantic import BaseModel, Field

from .memory import mentioned_titles
from .schema import AgentState


class VenueClaim(BaseModel):
    venue: str = Field(min_length=1, description="草稿实际给出的完整地点原文，包括猜测值。")
    evidence_index: int | None = Field(strict=True, description="venue_evidence 中支持该地点的下标（从 0 开始），无依据填 null。")


_LOCATION = r"(?:场地|地点|场馆|会场|地址)"
_EVENT = r"(?:答辩|展览|展映|会议|比赛|活动)"
_WHERE = re.compile(
    rf"在哪[里儿]|哪[个间座家栋]\w{{0,3}}(?:厅|馆|楼|室|中心|酒店)|"
    rf"{_LOCATION}.{{0,8}}(?:哪|什么|[？?])|(?:告诉我|提醒我).{{0,6}}{_LOCATION}"
)
_ASSIGN = re.compile(
    rf"^\s*(?:项目|作品)?(?:的)?(?:{_EVENT}(?:的)?{_LOCATION}?|{_LOCATION})?"
    r"(?:现在|目前|最终|已)?(?:改为|改到|改在|改成|调整为|调整到|更改为|定在|安排在|设在|位于|是在|在|是|为|[:：])"
)
_CORRECTION = re.compile(r"(?:改为|改到|改在|改成|调整为|调整到|更改为)")
_NONFACT = re.compile(r"吗|是否|假设|如果|可能|也许|好像|听说|不确定|据说")
_UNCERTAIN = re.compile(r"还没|尚未|未定|待定|不确定|不清楚|不知道|无法确认|不能确认|没有|能.{0,8}(?:确认|告诉|补充)|请.{0,8}(?:确认|提供|告诉)|请问|哪个|哪里")
# Ignore generic venue vocabulary in clarification questions, keeping named/numbered rooms.
_GENERIC = re.compile(r"哪(?:个|一间|一个|栋|间|座)?(?:大厅|场馆|会场|展厅|教室|厅|馆|楼|室)|场馆|会场")
_NAMED_ROOM = re.compile(r"[\w-]+(?:厅|馆|楼|室|酒店|广场|大厦)")
_MISSING_HALL_NUMBER = re.compile(
    r"(?:答辩的?|具体的?|(?<=的)|(?<![\w-]))厅号(?:目前|暂时|暂|尚)?"
    r"(?:未知|不详|未确认|未确定|没有记录|无记录)"
)
_LOCATION_GUESS = re.compile(r"(?:^|[，,。；;]|可能|大概|也许|答辩|场地|地点|安排|定|是)在(?!哪|何处)\w+")


def venue_question(text: str) -> str | None:
    titles = mentioned_titles(text)
    if len(titles) != 1:
        return None
    question = text.replace(titles[0], "")
    if re.search(r"原来|原先|最初|以前|怎么走|怎么去", question):
        return None
    return titles[0] if _WHERE.search(question) else None


def _stated_venues(text: str, title: str) -> list[str]:
    """Only read affirmative assignments by the named subject, preserving question punctuation."""
    values: list[str] = []
    for sentence in re.findall(r"[^。！？!?；;\n]+[。！？!?；;]?", text):
        if sentence.endswith(("?", "？")) or _NONFACT.search(sentence) or mentioned_titles(sentence) != [title]:
            continue
        tail = sentence.partition(title)[2].rstrip("。！!；;")
        if _WHERE.search(tail):
            continue
        tail = re.split(r"[，,]", tail, maxsplit=1)[0]
        if not re.match(rf"^(?:项目|作品)?的?(?:{_EVENT}|{_LOCATION}|在|位于)", tail):
            continue
        change = _CORRECTION.split(tail)
        if len(change) > 1 and re.match(rf"^(?:项目|作品)?的?(?:{_EVENT}的?)?{_LOCATION}", tail):
            value = change[-1]  # e.g. 场地从旧址改到新址
        elif match := _ASSIGN.match(tail):
            if re.fullmatch(rf"(?:项目|作品)?的?{_EVENT}(?:是|为)", match[0]):
                continue  # “活动是迎新” does not assign a venue.
            value = tail[match.end():]
        else:
            continue
        value = re.split(r"[，,（(]", value, maxsplit=1)[0].strip().removesuffix("了").strip(" “「」”")
        if value and not _UNCERTAIN.search(value):
            values.append(value)
    return values


def _venue_event(text: str, title: str) -> str | None:
    # Only read the event directly attached to this title. The title itself,
    # a room name such as 会议厅, or a second topic may also contain event words.
    _, found, tail = text.partition(title)
    if not found or title in tail:
        return None
    match = re.match(rf"\s*(?:项目|作品)?的?({_EVENT})", tail)
    if not match or match[1] == "活动":
        return None
    if _ASSIGN.match(tail) or re.match(rf"的?{_LOCATION}", tail[match.end():]):
        return match[1]
    return None


def venue_scope(state: AgentState, title: str) -> AgentState:
    """Exclude only a positively identified *different* event, on both reads."""
    event = _venue_event(state.user_input, title)
    if not event or set(re.findall(_EVENT, state.user_input.replace(title, ""))) != {event}:
        return state
    # Do not change general fact indices or use the turn ID to distinguish
    # events. A single turn can mention two rooms for the same project.
    return state.model_copy(update={
        field: [row for row in getattr(state, field) if _venue_event(row.value, title) in (None, event)]
        for field in ("extracted_memories", "retrieved_memories")
    })


def venue_evidence(state: AgentState, title: str, history: list[dict[str, str]]) -> list[dict[str, str]]:
    # Turn IDs are opaque. Prefer the current user's words, then current extraction and recall.
    for group in ([(state.turn_id, state.user_input)],
                  [(m.source_turn_id, m.value) for m in state.extracted_memories],
                  [(m.source_turn_id, m.value) for m in state.retrieved_memories]):
        found = [{"source": source, "venue": venue} for source, value in group for venue in _stated_venues(value, title)]
        if found:
            return found
    for message in reversed(history):
        if message["role"] == "user":
            values = _stated_venues(message["content"], title)
            if values:
                return [{"source": "chat_history/user", "venue": v} for v in values]
    return []


def _recheck_missing_venue(state: AgentState, title: str, evidence: list[dict[str, str]]) -> bool:
    """Allow one more selection for a single, matching room. Never authorize a reply here."""
    if len(evidence) != 1:
        return False
    room = evidence[0]["venue"]
    if not _NAMED_ROOM.fullmatch(room) or re.search(r"或|以及|待定|不是|不在", room):
        return False
    events = set(re.findall(_EVENT, state.user_input.replace(title, "")))
    return any(
        row.source_turn_id == evidence[0]["source"] and _stated_venues(row.value, title) == [room]
        and (not events or events == set(re.findall(_EVENT, row.value.replace(title, ""))))
        for row in (*state.extracted_memories, *state.retrieved_memories)
    )


def venue_revision(title: str, draft: str, claims: list[VenueClaim], evidence: list[dict[str, str]],
                   *, first_miss: AgentState | None = None) -> str | None:
    if first_miss is not None and _recheck_missing_venue(first_miss, title, evidence):
        return "有可核对的场地记录，请重查所问项目和事项，只逐字摘录地点，不要组成新句子。"
    places = {item["venue"] for item in evidence}
    text = draft.replace(title, "")
    # “答辩厅号未知”描述缺失的属性。仍须核对这句话后面可能出现的具体厅名。
    claim_text = _MISSING_HALL_NUMBER.sub("", text)
    # A tool response may invent a claim/extract the project title even from a neutral clarification.
    # Only a span that actually names a venue in the draft can be a citation candidate.
    claims = [c for c in claims if c.venue in claim_text and not re.fullmatch(_LOCATION, c.venue)]
    if len(places) == 1 and claims:
        place, = places
        supported = all(c.evidence_index is not None and 0 <= c.evidence_index < len(evidence)
                        and c.venue == evidence[c.evidence_index]["venue"] for c in claims)
        negated = re.search(r"(?:不在|不是|并非|不再是|不再在)\s*" + re.escape(place), text)
        if supported and not negated and not _NAMED_ROOM.search(_GENERIC.sub("", claim_text.replace(place, ""))):
            return None
    if (not claims and (_UNCERTAIN.search(text) or claim_text != text) and not _NAMED_ROOM.search(_GENERIC.sub("", claim_text))
            and not _LOCATION_GUESS.search(text)):
        return None
    if len(places) == 1:
        place, = places
        return f"请核对{title}的场地记录，按已确认的「{place}」重写，不要引用其他项目或旧地点。"
    return f"{title}的场地缺少唯一可核对的依据，请删去具体地点，向用户简短确认。"
