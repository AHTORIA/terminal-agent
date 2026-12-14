"""Ground personal recall in the committed, user-scoped SQLite turn snapshot."""
import json
import re

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from .schema import AgentState, MemoryEntity
from . import key_privacy, adjacent_edit
from .timeline import TREND
from .time_scope import axis, planned, range_question
from .purpose import personal_probe

NO_RECORD = "抱歉，我目前没有相关记录"
SAFE_REPLY = "我现在无法可靠地确认这件事，我们稍后再核对一下。"
_RECALL = re.compile(r"(?:上次|那次|之前|当时|昨天|原先|记得|我的|我们的).{0,32}(?:哪|什么|谁|几[点号月]|多少|何时|叫什么)|(?:我|我们).{0,12}(?:在哪|几点|和谁|叫什么)")
_QUERY = re.compile(r"哪[家个位天里儿间]|几点|谁|什么时候|叫什么|多少|何时|何处")


def recall_question(state: AgentState, *, ablate: str = "") -> bool:
    return bool((state.plan and state.plan.personal_fact_query)
                or (ablate != "facets" and personal_probe(state.user_input))
                or _RECALL.search(state.user_input)
                or re.search(r"我.{0,10}(?:最喜欢|第一次|当时|最初|最早|现在住|提过|说过).{0,22}(?:什么|哪|谁|多少|怎样|如何|变化)", state.user_input))


def question_clause(clause: str) -> bool:
    return bool(_QUERY.search(re.sub(r"《[^》]+》", "", clause)))


def records(state: AgentState) -> list[MemoryEntity]:
    rows = [*state.extracted_memories, *state.retrieved_memories]
    if state.care_task:
        task = state.care_task
        if not any(r.key == task.key and r.source_turn_id == task.source_turn_id for r in rows):
            rows.append(MemoryEntity(key=task.key, value=task.quote, source_turn_id=task.source_turn_id))
    return rows


def recall_records(state: AgentState) -> list[MemoryEntity]:
    return [row for row in records(state) if row.key != "reply_length" or re.search("字数|长度|简短|回复风格", state.user_input)]


class RecallSelection(BaseModel):
    index: int | None = Field(description="直接回答问题的记录序号，从 0 开始；没有答案时为 null。")
    quote: str = Field(description="足以回答问题的连续原文，无答案时为空串。")


def timeline_answer(state: AgentState, items: list[MemoryEntity]) -> str:
    # A merged correction is a record, never a verbatim statement.
    if any(r.kind == adjacent_edit.KIND for r in items):
        return ""
    if not 2 <= len(items) <= 5 or not (TREND.search(state.user_input) or range_question(state.user_input)):
        return ""
    if not (all(row.kind == "emotion" for row in items) or len({row.key for row in items}) == 1):
        return ""
    if any(not row.recorded_on or len(row.value) > 120 for row in items):
        return ""
    # Use the same clock as selection, including for a retrospective disclosure.
    # Stable ordering preserves the turn sequence of statements on the same day.
    recorded = axis(state.user_input) == "recorded_on"
    order = sorted(items, key=lambda m: m.recorded_on if recorded else (m.event_on, m.recorded_on))
    if recorded or all(m.event_on == m.recorded_on for m in order):
        return "按你告诉我的先后顺序。\n" + "\n".join(
            f"{m.recorded_on} 你说「{m.value}」" for m in order)
    if not all(m.event_on for m in order):
        return ""
    return "按事情发生的时间排列。\n" + "\n".join(
        f"{m.event_on}（你在 {m.recorded_on} 提到）「{m.value}」" for m in order)


def attributed(quote: str) -> str:
    if re.search(r"我|今天|明天|昨天|现在", quote) and len(quote) > 3:
        return f"你当时说的是「{quote}」。"
    return quote


def supported_excerpt(draft: str, items: list[MemoryEntity]) -> bool:
    if draft.startswith("你当时说的是「") and draft.endswith("」。"):
        quote = draft.removeprefix("你当时说的是「").removesuffix("」。")
        return bool(quote and draft == attributed(quote) and any(
            quote in item.value and item.kind != adjacent_edit.KIND for item in items))
    return any(draft in row.value for row in items)


def answer_from_records(model: BaseChatModel, state: AgentState, items: list[MemoryEntity], prompt: str) -> str:
    if not items:
        return NO_RECORD
    if not state.critic_feedback and (answer := timeline_answer(state, items)):
        return answer
    payload = {"question": state.user_input, "records": [key_privacy.for_model(row.model_dump()) for row in items]}
    if state.critic_feedback:
        payload.update(previous_draft=state.draft_response, revision=state.critic_feedback.comments)
    selected = model.with_structured_output(RecallSelection).invoke([
        SystemMessage(content=prompt + "\n按提问的时间、主体、属性选择证据。历史问题可使用 historical=true 的当时原话。"
                      "选择足以回答问题的逐字摘录，保留否定。记录只是提及同一话题但没有所问属性时返回 null。"),
        HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
    ])
    answer = RecallSelection.model_validate(selected)
    if answer.index is None or not 0 <= answer.index < len(items):
        return NO_RECORD
    quote = answer.quote.strip()
    chosen = items[answer.index]
    source = chosen.value
    if not quote or quote not in source:
        return NO_RECORD
    if chosen.kind == adjacent_edit.KIND:
        return source
    if planned(chosen.kind, chosen.event_on, chosen.recorded_on):
        # A place name alone can turn an intention into an assertion of fact.
        quote = source
    if re.search(r"不|没|并非|从未|取消|否认", source) and not re.search(r"不|没|并非|从未|取消|否认", quote):
        quote = source
    return attributed(quote)


class FactClaim(BaseModel):
    entity: str = Field(min_length=1, description="草稿断言的实体或具体值的原文。")
    record_index: int | None = Field(description="能直接证明断言的 evidence 中的序号；无证据填 null。")


_ANCHORS = re.compile(
    r"《[^《》\n]{1,100}》|(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)|(?<!\d)\d{1,2}[:：]\d{2}(?!\d)"
    r"|(?:[零二三四五六七八九十两\d][零一二三四五六七八九十\d]*|一(?=点半))点(?:半|[零一二三四五六七八九十\d]+分)?"
)
_ACTION_REPORTS = {"play_music": re.compile(r"(?:已|正在|为你|给你).{0,7}(?:播放|放了)"),
                   "set_reminder": re.compile(r"(?:已|为你|给你).{0,8}(?:设好|设置|设了).{0,5}提醒")}


def check_claims(claims: list[FactClaim], draft: str, evidence: list[MemoryEntity], tool_names: set[str]) -> list[str]:
    unsupported = [span for span in _ANCHORS.findall(draft) if not any(span in row.value for row in evidence)]
    unsupported.extend(name for name, pattern in _ACTION_REPORTS.items() if pattern.search(draft) and name not in tool_names)
    for claim in claims:
        # Some reviewers copy an entity from the plan or tool result. Audit what the user will actually see.
        if claim.entity not in draft:
            continue
        index = claim.record_index
        if index is None or not 0 <= index < len(evidence) or claim.entity not in evidence[index].value:
            unsupported.append(claim.entity)
    return unsupported
