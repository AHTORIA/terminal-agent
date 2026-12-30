"""Recent first-person evidence for a retrospective that has no current factual match.

A quoted user statement is not a new permanent fact. A model reply, an imported transcript
or a tombstoned message must never serve as the missing evidence.
"""
from __future__ import annotations

from datetime import date, timedelta
import re

from .grounding import recall_records
from .local_tools import requested_tools
from .name_control import direct_question
from .schema import AgentState, MemoryEntity

_RETROSPECTIVE = re.compile(r"上(?:一)?次|上回|那次|之前|以前|当时|前面|昨天|昨日|前天|那天")
_CHANGED = re.compile(r"现在|如今|目前|最新|此刻|原来.{0,10}(?:还是|或者)|[《》]")
_NONREPORT = re.compile(
    r"假如|如果|要是|万一|假设|是否|[吗么][呀啊呢]?[。！]?$|据说|听说|例如|举例|编造|"
    r"(?:^|[，,])(?:他|她|它|你)|[他她它你](?:说|告诉|问)|别人|朋友|同事|转述|故事里|据称|告诉我|"
    r"帮忙|提醒|记错|说错|纠正|更正|并非|并没|不曾|没有|不是|"
    r"记住|别记|不要存|别存|别叫|别喊|忘掉|删除|移除|只回|只说|"
    r"^(?:帮我|请|你能|你可以|麻烦)|[“”「」『』\"《》]"
)
_RELATIVE = re.compile(r"今天|明天|昨天|后天|前天|这周|下周|现在|目前|刚才|刚刚|这次|今日|明日|昨日|上周|今晚|昨晚|这几天|最近|本月")
_PREFIX = re.compile(r"^(?:今天|今日|刚才|刚刚|这次|现在|目前)[，, ]*")
_QUESTION = re.compile(r"为什么|哪里|哪[个天家次里儿]|怎么|何时|什么|请问|多少|谁|几[时点号]")


def episode_records(state: AgentState, history: list[dict[str, str]],
                    confirmed: tuple[tuple[date, str], ...], today: date) -> list[MemoryEntity]:
    """Require both a confirmed local handoff and the same dated user text in visible history."""
    text = state.user_input
    if (not confirmed or not state.stored_turn or recall_records(state)
            or not _RETROSPECTIVE.search(text) or _CHANGED.search(text)
            or direct_question(text) or requested_tools(text)
            or state.history_version is None or state.name_revision != state.history_version):
        return []
    # A stale, removed or out-of-context pair must not return via the handoff list.
    visible = {(m.get("said_on", today.isoformat()), m["content"]) for m in history if m["role"] == "user"}
    day = today-timedelta(days=2) if "前天" in text else (
        today-timedelta(days=1) if "昨天" in text or "昨日" in text else None)
    result = []
    for observed, raw in reversed(confirmed):
        if ((observed.isoformat(), raw) not in visible or observed > today
                or (day is not None and observed != day)):
            continue
        # A question can contain a candidate answer. Discard it as a whole.
        for segment in re.findall(r"[^。！？!?\n；;]+[。！？!?\n；;]?", raw):
            if segment.rstrip().endswith(("?", "？")) or _QUESTION.search(segment):
                continue
            if _NONREPORT.search(segment.strip()) or requested_tools(segment):
                continue
            statement = segment.strip(" \t\r\n。！!；;")
            # Keep context across commas. Remove a leading deictic marker only
            # when the rest is an intact quote. Reject mixed or ambiguous dates.
            statement = _PREFIX.sub("", statement)
            if ("我" not in statement or len(statement) < 4 or _RELATIVE.search(statement)
                    or _NONREPORT.search(statement)):
                continue
            result.append(MemoryEntity(key="past_user_quote", value=statement,
                                       source_turn_id="user-"+observed.isoformat()))
            if len(result) >= 8:
                return result
    return result
