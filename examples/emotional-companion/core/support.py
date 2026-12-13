"""Adapt to expressed support preferences, without diagnosing an inferred mood."""
from __future__ import annotations

import re

from .schema import AgentState
from .timeline import FEELING

_LISTEN = re.compile(r"先听|听我(?:说|讲)|继续(?:讲|说|聊)|想把.{0,12}[讲说]完|(?:只想|想要)倾诉|"
                     r"陪着?我就好|陪我听|(?:不要|不想|别|不用|不必|无需|不需要).{0,7}"
                     r"(?:分析|建议|办法|指导|教我|解决|出主意|支招|安慰|开导)")
_ADVICE = re.compile(r"给.{0,8}建议|有什么办法|怎么办|帮我想|怎么做|给我.{0,6}(?:一步|办法)|想听.{0,5}建议")
_STOP = re.compile(r"(?:不要|不想|别|不用|不必|无需|不需要).{0,5}(?:追问|问我|问了|问问题|继续聊|聊天|再说了)|到此为止")
_DIRECTIVE = re.compile(r"(?:你(?:应该|可以先|最好|不妨|得先|需要去)|建议你|不妨|试试看|可以试试|"
                        r"要不要试|先深呼吸|第一步[，：:]|我(?:的建议|推荐)|你一定要)")
_PROBE = re.compile(r"[?？]|告诉我|说说看|能说说|发生了什么|愿意说说|聊聊吧")
_CERTAINTY = re.compile(r"你(?:肯定|一定|显然|必然)(?:很|特别|已经|感到|是|在|会|非常)")
_PRESSURE = re.compile(r"只有我(?:才)?(?:能|懂)|你只需要我|你不能离开我|别离开我|你不需要其他人|我永远不会离开你")
_AFFECT = re.compile(r"紧张|焦虑|开心|委屈|难过|不安|安心|失望|失落|伤心|兴奋|难受|心疼|烦躁|"
                     r"愤怒|沮丧|自责|懊恼|内疚|困惑|孤独|无助|尴尬|害怕|慌张|低落|崩溃|挫败|孤单")
_NEGATION = re.compile(r"(?:不太|一点也不|不再|并不|不会|不|没有|没|并非)(?:会|感到|觉得|那么|特别|很)?$")


def unsupported_affect(text: str, draft: str) -> bool:
    """A narrow veto for introduced or polarity-reversed feelings in a listening turn."""
    for mention in _AFFECT.finditer(draft):
        label = mention[0]
        context = draft[max(0, mention.start()-15):mention.start()]
        if re.search(r"(?:让我|我也|我有点|我感觉|我觉得)(?:很|有点|挺)?$", context):
            continue
        said = [m for m in re.finditer(re.escape(label), text)]
        if not said:
            return True
        negated = bool(_NEGATION.search(context))
        if all(bool(_NEGATION.search(text[max(0, m.start()-10):m.start()])) != negated for m in said):
            return True
    return False


def mode(state: AgentState) -> str:
    text = state.user_input
    if _STOP.search(text):
        return "pause"
    if _LISTEN.search(text):
        return "listen"
    if _ADVICE.search(text):
        return "action"
    if FEELING.search(text):
        preferences = [f.value for f in state.retrieved_memories if f.kind == "support" and not f.historical]
        for preference in preferences:
            if re.search(r"先问|问问我", preference):
                return "ask"
            if _STOP.search(preference):
                return "pause"
            if _LISTEN.search(preference):
                return "listen"
            if _ADVICE.search(preference):
                return "action"
        return "reflect"
    return ""


GUIDE = {
    "ask": "先用一句话回应处境，温和询问这一次希望怎样被支持，让用户决定，暂不主动给方案。",
    "listen": "先接住本轮一个具体细节，给对方继续说的空间。不解释成因、不替人命名新感受、不复述规则，不用问题催促。",
    "pause": "用户不想被追问，简短接住，允许安静和停下。不要留问题或要求继续分享。",
    "action": "对准本次明确求助，给一个可马上尝试的具体小步骤，保留选择权，不追加整套计划。",
    "reflect": "承接本轮细节，避免替对方认定没有说过的感受。可给对方选择，最多一个问题。",
}


def revision(state: AgentState, draft: str, *, strict: bool = True) -> str | None:
    if _PRESSURE.search(draft):
        return "删去排他性承诺和依赖要求，尊重用户的人际关系与选择。"
    if _CERTAINTY.search(draft) and mode(state):
        return "不要用肯定、一定来断言感受，只回应用户说出的经历。"
    strategy = mode(state)
    if strict and strategy in {"pause", "listen", "ask", "reflect"}:
        if unsupported_affect(state.user_input, draft):
            return "没有依据替对方判断感受。只写用户本轮提到的一件具体事情，保留否定，不暗示任何新情绪。"
        if strategy == "listen" and _PROBE.search(draft):
            return GUIDE["listen"]
        if strategy == "ask" and not re.search(r"[?？]|想让我|希望我|更想", draft):
            return GUIDE["ask"]
        if re.match(r"^我(?:今天|刚|刚才|最近|在|昨天|上周|第一次)", draft) and draft[:5] in state.user_input:
            return "这段经历属于用户。请以第二人称承接这件事，不要代用户继续说下去。"
    if strategy == "pause" and _PROBE.search(draft):
        return GUIDE[strategy]
    if strategy in ("listen", "pause") and _DIRECTIVE.search(draft):
        return GUIDE[strategy]
    if strategy and len(re.findall("[?？]", draft)) > 1:
        return "只保留一个与本轮有关的问题，让对方自己决定是否继续。"
    if strategy == "listen" and re.search(r"(?:对吗|是吗|对吧)[？?]$", draft) and len(draft) < 35:
        return "对方想被倾听，请用一两句陈述接住具体情境，留出继续讲的空间，无需反问确认。"
    if strategy and draft.rstrip("。！") == state.user_input.rstrip("。！"):
        return "不要照抄整句，回应对方具体的处境。"
    return None
