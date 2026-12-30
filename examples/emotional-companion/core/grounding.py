"""Ground personal recall in the committed, user-scoped SQLite turn snapshot."""
import json
import re

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from .directives import mask_copied_time, mask_quotes, reported_speech, wording_time
from .name_control import direct_question
from .schema import AgentState, MemoryEntity

NO_RECORD = "抱歉，我目前没有相关记录"
SAFE_REPLY = "我现在无法可靠地确认这件事，我们稍后再核对一下。"
_RECALL = re.compile(r"(?:上次|那次|之前|当时|昨天|原先|记得|我的|我们的).{0,32}(?:哪|什么|谁|几[点号月]|多少|何时|叫什么)|(?:我|我们).{0,12}(?:在哪|几点|和谁|叫什么)")
_QUERY = re.compile(r"哪[家个位天里儿间]|几点|谁|什么时候|叫什么|多少|何时|何处")


# An explicit question about the user's earlier statements is a lookup even
# when the planner calls it small talk. Do not promote a quoted example, a
# statement or the second half of a mixed correction to a read-only turn.
_PRIOR = re.compile(
    r"(?:请问[，, ]*)?(?:你|您)?(?:还)?记(?:不记)?得(?:我们?|咱们?)"
    r"(?:以前|之前|当时|上次|曾经)?(?:说过?|提到过?|提过|告诉过?你)?"
    r"(?P<body>[^。！？!?；;\n]{1,160})(?P<end>[？?]?)"
)


def prior_question(text: str) -> str:
    """Return query text, never a usable fact or an inferred answer."""
    match = _PRIOR.fullmatch(text.strip())
    if not match:
        return ""
    body = match["body"]
    if match["end"] or body.endswith(("吗", "么")) or re.search(r"怎么|怎样|如何", body):
        return body
    return ""


def recall_question(state: AgentState) -> bool:
    return bool((state.plan and state.plan.personal_fact_query) or _RECALL.search(state.user_input)
                or prior_question(state.user_input) or direct_question(state.user_input))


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


def answer_from_records(model: BaseChatModel, state: AgentState, items: list[MemoryEntity], prompt: str,
                        *, calendar: dict[str, str] | None = None) -> str:
    if not items:
        return NO_RECORD
    payload = {"question": state.user_input, "records": [row.model_dump() for row in items]}
    if state.critic_feedback:
        payload.update(previous_draft=state.draft_response, revision=state.critic_feedback.comments)
    selected = model.with_structured_output(RecallSelection).invoke([
        SystemMessage(content=prompt + "\n选择与主体、属性均相符的最新证据。只交付记录中的逐字摘录；有歧义或信息不足返回 null。"),
        HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
    ])
    answer = RecallSelection.model_validate(selected)
    if answer.index is None or not 0 <= answer.index < len(items):
        return NO_RECORD
    quote = answer.quote.strip()
    source = items[answer.index]
    if not quote or quote not in source.value:
        return NO_RECORD
    # Attach the date only after the selection has passed the original quote check.
    return calendar.get(source.key, quote) if calendar else quote


class FactClaim(BaseModel):
    entity: str = Field(min_length=1, description="草稿断言的实体或具体值的原文。")
    record_index: int | None = Field(description="能直接证明断言的 evidence 中的序号；无证据填 null。")


_ANCHORS = re.compile(
    r"《[^《》\n]{1,100}》|(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)|(?<!\d)\d{1,2}[:：]\d{2}(?!\d)"
    r"|(?:[零二三四五六七八九十两\d][零一二三四五六七八九十\d]*|一(?=点半))点(?:半|[零一二三四五六七八九十\d]+分)?"
)
_MUSIC_REPORT = re.compile(r"(?:已|正在|为你|给你).{0,7}(?:播放|放了)")
# Bind completion to the action, not just to a nearby "已". Cover verb–object,
# topic–comment and 把 constructions. Offers, instructions and reported
# speech are not the assistant asserting that a tool already ran.
_SPEAKER = r"(?:我(?:这边)?)?(?:刚(?:刚|才)?)?"
_RECIPIENT = r"(?:(?:帮|给|为)[你您])?(?:模拟)?"
_SET = r"(?:设置|设定|设(?=[好了完个])|安排|创建|添加)(?!不|失败)"
_DONE = r"(?:已(?:经)?(?:成功)?|成功)"
_COMPLETED = rf"(?:{_DONE}{_RECIPIENT}{_SET}|{_RECIPIENT}{_SET}(?:好了?|了|完|成功))"
_REMINDER_REPORT = re.compile(
    rf"(?:好的?\s*)?(?:"
    rf"{_SPEAKER}{_COMPLETED}.*提醒|"
    rf"(?:[你您]的)?提醒{_SPEAKER}{_COMPLETED}|"
    rf"{_SPEAKER}{_DONE}?{_RECIPIENT}把.*提醒{_COMPLETED}|"
    rf"我{_DONE}[^否没未不]*并(?:且)?{_COMPLETED}.*提醒)"
)


# Chat has no authority to cancel foreground items or deliver notifications.
# Scope to positive completion reports in the speaker's own voice. In particular,
# "I deleted the draft" and "she said the reminder was cancelled" are not actions.
_MEMORY_OBJECT = r"(?:记忆|记录|偏好|称呼|昵称)"
_ACTION_OBJECT = rf"(?:{_MEMORY_OBJECT}|提醒)"
_REMOVED = r"(?:删除|删掉|清空|移除|清除|抹去|忘掉)"
_DELIVERY = r"(?:取消|撤销|发出|送达|发送|推送)"
_WRITTEN = r"(?:保存|写入|存入|更新|修改|记住|记下)"
# In reply to a storage request a bare "saved" can also assert a write.
_REQUEST_WRITE = re.compile(r"(?:请|帮我|麻烦你|给我|^)(?:你)?(?:记住|记下|保存|存入|写入)")
_ACK_WRITE = re.compile(
    rf"{_SPEAKER}(?:{_DONE}{_RECIPIENT}{_WRITTEN}(?:了|成功)?|{_RECIPIENT}{_WRITTEN}(?:了|好[了啦]?|成功))"
)
_ACTION = rf"(?:{_REMOVED}|{_DELIVERY}|{_WRITTEN})"
_FINISHED = re.compile(
    # A marker like 已收到 or 已看过 does not assert a subsequent action.
    # For an object-first sentence require a bare topic or a user-specific one.
    rf"(?:{_SPEAKER}{_DONE}|(?:(?:[你您](?:之前)?的|这条|那条).{{0,20}})?{_ACTION_OBJECT}{_DONE})"
    rf"{_RECIPIENT}(?:(?:把|将)(?!{_ACTION}).{{1,48}}?)?(?P<verb>{_ACTION})"
)


def unsupported_report(draft: str, *, user_input: str, name_removed: bool,
                       written_keys: set[str], isolated: bool, confirmed_only: bool = False) -> str | None:
    reported = False
    save_requested = isolated or confirmed_only or _REQUEST_WRITE.search(mask_quotes(user_input))
    for match in re.finditer(r"([^，,。！？!?；;～~\n]+)([，,。！？!?；;～~\n]|$)", mask_quotes(draft)):
        clause = match[1].strip()
        own_claim = (not reported and match[2] not in ("?", "？")
                     and not clause.endswith(("吗", "么")) and not reported_speech(clause))
        if own_claim and not written_keys and save_requested and _ACK_WRITE.fullmatch(clause):
            return "本轮没有写入个人记忆"
        prefix = _FINISHED.match(clause)
        if own_claim and prefix:
            verb = prefix["verb"]
            tail = clause[prefix.end():]
            if not re.search(r"没|未|无法|不能|失败|不了", tail):
                if (confirmed_only or isolated) and not written_keys and verb in {"记住", "记下", "保存", "存入", "写入"}:
                    return "本轮没有写入个人记忆"
                if "提醒" in clause and re.fullmatch(_DELIVERY, verb):
                    return "聊天不能取消本页提醒或确认通知送达"
                if re.search(_MEMORY_OBJECT, clause):
                    about_name = re.search(r"称呼|昵称", clause)
                    if re.fullmatch(_WRITTEN, verb):
                        if not written_keys:
                            return "本轮没有写入个人记忆"
                        if about_name and "preferred_name" not in written_keys:
                            return "本轮没有写入称呼"
                    if re.fullmatch(_REMOVED, verb) and not (name_removed and about_name):
                        return "没有执行这项记忆移除操作"
        reported = match[2] in (",", "，") and (reported or reported_speech(match[0]))
    return None


def _reports_reminder(draft: str) -> bool:
    reported = False
    for match in re.finditer(r"([^，,。！？!?；;～~\n]+)([，,。！？!?；;～~\n]|$)", mask_quotes(draft, boundary=True)):
        clause = match[1].strip()
        question = match[2] in ("?", "？") or clause.endswith(("吗", "么"))
        instruction = re.match(_SET, clause) and re.search(r"提醒(?:之?后|再|就|才)", clause)
        if not reported and not question and not instruction and _REMINDER_REPORT.match(clause):
            return True
        reported = match[2] in (",", "，") and (reported or reported_speech(match[0]))
    return False


def check_claims(claims: list[FactClaim], draft: str, evidence: list[MemoryEntity], tool_names: set[str],
                 *, wording_source: str = "") -> list[str]:
    scoped = mask_copied_time(draft, wording_time(wording_source))
    current = wording_source.strip()

    def echoes_title(span: str) -> bool:
        # The caller withholds wording_source for lookups and tool results.
        # Quoting the entire current message needs no memory write. This
        # exception applies only to matching title marks, never dates/times.
        return (bool(re.fullmatch(r"《[^《》\n]{1,100}》", span))
                and current in (span[1:-1], span))

    def supported(span: str, row: MemoryEntity) -> bool:
        # Explicit claims below still need a correct record and index.
        return span in row.value or (echoes_title(span) and span[1:-1] == row.value)

    unsupported = [
        span for span in _ANCHORS.findall(scoped)
        if not echoes_title(span) and not any(span in row.value for row in evidence)
    ]
    if "play_music" not in tool_names and _MUSIC_REPORT.search(draft):
        unsupported.append("play_music")
    if "set_reminder" not in tool_names and _reports_reminder(draft):
        unsupported.append("set_reminder")
    for claim in claims:
        # Some reviewers copy an entity from the plan or tool result. Audit what the user will actually see.
        if claim.entity not in draft:
            continue
        index = claim.record_index
        if index is None or not 0 <= index < len(evidence) or not supported(claim.entity, evidence[index]):
            unsupported.append(claim.entity)
    return unsupported
