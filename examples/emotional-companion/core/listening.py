"""A narrow response path for a direct, current request to listen.

No remembered preference, silence or model plan can activate it. The last
candidate still goes through the same critic, length check and snapshot checks.
"""
from __future__ import annotations

import re

from . import purpose, quote_voice, settings, support
from .local_tools import requested_tools
from .schema import MAX_DRAFTS, AgentState, ResponsePlan
from .timeline import CORRECTION


# A bare prohibition, a routine and an independent task are not invitations to
# replace the answer with an acknowledgement.
_OTHER = re.compile(r"帮我|替我|只回|只说[「“]|复述|翻译|代写|分析一下|请问|你觉得|记得|回忆|查一下|告诉我|"
                    r"希望你问|你问我|请你问|应该怎么|你怎么|能不能给|怎么办|你讲|你说说")
_OTHER_AUDIO = re.compile(r"先听(?!听?我(?:说|讲|把)|着|完我|[吧啊吗?？]$)")
_SELF = re.compile(rf"(?:我|现在|此刻|今天|这会儿?|心里|觉得|感觉|还有|还是|真的){{0,5}}"
                   rf"(?P<words>(?:有点儿?|有些|很|挺|特别|真|好|非常)?(?:{support._AFFECT.pattern}))(?:的|了)?")
_OTHER_PERSON = re.compile(rf"{support._OTHER}|女儿|儿子|孩子|伴侣|父亲|母亲")
_PROBE = re.compile(r"什么|为何|哪[一件个种里儿]|几[点个次天]|谁|怎么|怎样|如何|是否|[吗么]$|(?:然后|后来|接着)呢|[?？]")
_INTERPRET = re.compile(r"其实你|你其实|因为|所以|是怕|才会|说明你|意味着|看来你|你心底|潜意识|"
                        r"你(?:刚才|曾经|之前|上次|以前|还)?(?:说过|提过|告诉过)|我记得")
_LISTENER = re.compile(r"(?:嗯+|啊|哦|好(?:的|啊)?|我(?:在(?:这[儿里])?)?(?:认真|静静地?)?(?:听(?:着|见了|到了|你说)?|陪着?你)"
                       r"|我在(?:这[儿里])?|慢慢来|你慢慢说|不着急|不用急)(?:呢|啊|呀|的)?")
_GUIDE = "只回应对方现在说出的感受或处境，加一句自然的陪伴。别推测原因或接下来的进展，不要复读或提问。"


def explicit(text: str) -> bool:
    direct, _ = support._direct_clauses(text)
    if not any(support._LISTEN.search(c) and not _OTHER_AUDIO.search(c) for c in direct):
        return False
    if (purpose.current_request(text) != "listen" or CORRECTION.search(text)
            or purpose.personal_probe(text) or requested_tools(text)):
        return False
    for c in direct:
        if support._NO_ADVICE.search(c) or support._NO_ANALYSIS.search(c) or support._NO_PROBE.search(c):
            continue
        if (support._ADVICE.search(c) or support._ASK.search(c) or _OTHER.search(c)
                or c.endswith(("?", "？")) and not support._LISTEN.search(c)):
            return False
    return True


def direct_plan(text: str):
    if (not explicit(text) or not _feeling(text) or _OTHER_PERSON.search(text)
            or any(c in text for c in "“”「」『』\"'")):
        return None
    return ResponsePlan(intent="听对方说完当下的感受", tone="简短平和",
                        steps=["只回应对方刚说的感受，不解释原因，不追问。"], care_scope="skip")


def applies(state: AgentState, payload: dict) -> bool:
    return (not state.tool_receipts and not state.care_task and not settings.confirmation(state)
            and not any(k in payload for k in ("required_reply", "reported_reply", "support_boundary"))
            and support.mode(state) == "listen" and explicit(state.user_input))


def _feeling(text: str) -> str:
    """Only a simple, affirmative, present self-report, preserving its degree."""
    if support._IF.search(text):
        return ""
    direct, _ = support._direct_clauses(text)
    for clause in reversed(direct):
        if m := _SELF.fullmatch(clause):
            if "我" not in clause and _OTHER_PERSON.search(text):
                return ""
            if not support.unsupported_affect(text, "你" + m["words"]):
                return m["words"]
    return ""


def revision(text: str, draft: str) -> str:
    if issue := quote_voice.problem(text, draft):
        return issue
    if _PROBE.search(draft.rstrip("。！ ")) or _INTERPRET.search(draft):
        return _GUIDE
    if quote_voice.plain(draft) == quote_voice.plain(text).translate(str.maketrans("我你", "你我")):
        return _GUIDE
    # Once a clear feeling is available, keep assertions to a complete current
    # clause or that self-report. A substring could silently drop a negation.
    if words := _feeling(text):
        direct, _ = support._direct_clauses(text)
        quotes = {c.replace("我", "你") for c in direct if not support._LISTEN.search(c)}
        parts = re.findall(r"[^，,。！!；;、…\s]+", draft)
        mirror = re.compile(rf"(?:你|现在|这会儿|心里|听起来|我听见你|你说){{0,3}}{words}(?:啊|呀|呢|了|的)?")
        if (words not in draft or not any(_LISTENER.fullmatch(c) for c in parts)
                or any(c not in quotes and not _LISTENER.fullmatch(c) and not mirror.fullmatch(c) for c in parts)):
            return _GUIDE
    elif re.search(r"现在在|已经|正在|马上就|肯定|一定|终于|内心|这说明|会让你", draft):
        return _GUIDE
    return ""


def prepare(state: AgentState, payload: dict) -> str:
    """Discard locally rejected drafts without asking the reviewer about them."""
    words = _feeling(state.user_input)
    payload["reply_task"] = _GUIDE + (f"对方自己说的是「{words}」。" if words else "")
    if not state.draft_count:
        return ""
    draft = state.draft_response or ""
    if not (words or revision(state.user_input, draft) or support.revision(state, draft)):
        return ""
    payload.pop("previous_draft", None)
    payload["critic_feedback"] = {**payload["critic_feedback"], "comments": _GUIDE}
    if (state.draft_count == MAX_DRAFTS - 1
            or (words and state.critic_feedback and state.critic_feedback.local_check == "倾听要求未通过")):
        return f"嗯，{words}啊。我在这儿听着。" if words else "嗯，我在这儿听着。"
    return ""
