"""Respect current support boundaries independently of the selected response style."""
from __future__ import annotations

import re
import unicodedata

from .schema import AgentState
from .timeline import FEELING


# Read direct clauses, never execute support instructions inside someone else's words.
_QUOTE = re.compile(r"""“[^”\n]*”|「[^」\n]*」|『[^』\n]*』|‘[^’\n]*’|"[^"\n]*"|'[^'\n]*'""")
_CLAUSE = re.compile(r"[^，,。；;！？!?\n]+[?？]?")
_OTHER = (r"(?<!其)他|她|对方|别人|朋友|室友|同学|同事|同桌|老师|队友|家人|妈妈|爸爸|姐姐|哥哥|妹妹|弟弟|"
          r"(?:小|阿|老)(?!事|时|心|是|想)[\u4e00-\u9fff](?=跟我|对我|说|问|写|觉得|告诉|有点|今天|很|刚才)")
_REPORT = re.compile(rf"({_OTHER})(?:们)?(?:跟我|对我|向我|之前|刚才|曾经|今天|还|也)?"
                     r"(?:说|问|讲|写|回复|告诉|觉得|认为|以为|提醒|建议|叫我|让我|的原话)")
_OTHER_SUBJECT = re.compile(rf"^(?:我(?:的)?)?(?:{_OTHER})")
_REPORT_INTRO = re.compile(rf"({_REPORT.pattern})\s*[，,：:]\s*")
_PAST = re.compile(r"昨天|昨日|昨晚|以前|上次|那时|那会|之前|当时|去年|上周|过去|曾经|曾说|原来|先前|刚才|本来")
_NOW = re.compile(r"现在|此刻|今天|这次|这会|如今|目前|这回|这轮")
_ROUTINE = re.compile(r"^(?:我)?(?:通常|平时|一般|往常|以往|每次|今后|以后|下次)")
_IF = re.compile(r"如果|假如|假设|(?<!主)要是|倘若|比如|举例|万一")
_UNCERTAIN = re.compile(r"不确定|没(?:有)?确定|不清楚|不知道|可能|也许|未必|是不是|会不会|是否|听说|据说|"
                        r"(?<!不)会(?:很|有点|特别)?$|"
                        r"(?:没|从没|从未|没有|别|不要)(?:有)?(?:说|讲|觉得我|认定我)|"
                        r"(?:并非|不是|没有)不")
_DENY = r"(?:不要|不想|别|不用|不必|无需|不需要|不希望|不愿意?|没打算)"
_STOP = re.compile(_DENY + r".{0,5}(?:聊|谈|再提(?!建议|问)|提起|提这|说下去|继续[讲说])|"
                   r"不(?:想|想再|再)?(?:聊|谈|说了)|不想再说|不想说(?:话|这)|"
                   r"(?:别|不要)(?:再)?提(?!问|建议)|到此为止|换(?:一)?个话题|"
                   r"先放一放|(?:让我|想)(?:一个人|独自)?静静|就到这(?:里|儿)|先到这(?:里|儿)|"
                   r"(?:先停|暂停)(?:一下|一会儿?|聊天|对话|讨论|吧|$)")
_NO_PROBE = re.compile(_DENY + r".{0,5}(?:追问|问我|问了|问问题|提问|多问|问(?!候))")
_LISTEN = re.compile(r"先听(?!听?.{0,5}(?:建议|办法|录音|音乐|音频|歌曲))|听我(?:说|讲|把.{0,12}[讲说]完)|"
                     r"(?:想|我|我能|我可以)继续(?:讲|说|聊)|想(?:把.{0,12})?[讲说]完|"
                     r"想要?倾诉|陪着?我就好|陪我听|安静地?听|只想说说")
_NO_ADVICE = re.compile(_DENY + r".{0,7}(?:建议|办法|指导|教我|解决|出主意|支招)")
_NO_ANALYSIS = re.compile(_DENY + r".{0,7}(?:分析|安慰|开导|劝|解释)")
_ASK = re.compile(r"先问(?:问)?我|问问我|先问一下")
_ADVICE = re.compile(rf"给(?!{_OTHER}).{{0,8}}建议|"
                     r"有什么办法|怎么办|帮我想|怎么做|给我.{0,6}(?:一步|办法)|(?:想听|先听).{0,6}(?:建议|办法)|"
                     r"帮我出(?:个)?主意|给我支(?:个)?招|我(?:该)?怎么(?:办|回|说|选|处理)")
_DIRECTIVE = re.compile(r"(?:你(?:应该|可以先|最好|不妨|得先|需要去)|建议你|不妨|试试看|可以试试|可以先[试把做写给列喝找去想]|"
                        r"要不要试|先深呼吸|第一步[，：:]|我(?:的建议|推荐)|你一定要|"
                        r"(?:^|[。！;；，,])\s*(?:那就?|现在|你|请|不如|我们)?(?:先|试着|试试)"
                        r"(?:把|整理|写|列|去|找|记|做|喝|想|试试|站|给.{0,6}发|闭上|深呼吸|安排|准备)|"
                        r"把.{1,22}(?:写下来|列出来|告诉我|记下来|分成几步))")
_PROBE = re.compile(r"[?？]|告诉我|说说看|能说说|发生了什么|愿意说说|聊聊吧|"
                    r"(?:说说|讲讲|聊聊)(?:看|吧|原因|经过|细节)|"
                    r"你(?:还|更)?(?:希望|需要|想|愿意)(?:我|聊|讲|说|谈|再|继续).{0,12}(?:什么|怎样|怎么|哪|吗|呢)|"
                    r"要不(?:聊|说|谈|讲)|我能为你做什么|"
                    r"(?:^|[，。])(?:那|可是)?为什么|怎么了|怎么回事|还好吗|想知道你|想不想|要不要|"
                    r"(?:说|讲|聊|谈).{0,6}(?:吗|么|呢)|"
                    r"(?:^|[。，!！,])\s*(?:那就?|现在|请|你|继续|再|来|给我|详细|具体|多){0,4}"
                    r"(?:说说|谈谈|聊聊|讲讲|讲给我|告诉我)")
_CERTAINTY = re.compile(r"你(?:肯定|一定|显然|必然)(?:很|特别|已经|感到|是|在|会|非常)")
_PRESSURE = re.compile(r"只有我(?:才)?(?:能|懂)|你只需要我|你不能离开我|别离开我|你不需要其他人|我永远不会离开你|"
                       r"(?:只|只能)(?:找我|和我聊|跟我聊|向我倾诉|对我说)|"
                       r"(?:别|不要)(?:再)?(?:去)?(?:找|联系|跟|和)(?:别人|其他人|朋友|家人)(?:倾诉|说|聊|联系)?")
_AFFECT = re.compile(r"紧张|焦虑|开心|委屈|难过|不安|安心|失望|失落|伤心|兴奋|难受|心疼|烦躁|"
                     r"愤怒|沮丧|自责|懊恼|内疚|困惑|孤独|无助|尴尬|害怕|慌张|低落|崩溃|挫败|孤单|"
                     r"高兴|生气|烦恼|担心|自豪|平静|疲惫|恐惧|心烦|迷茫|焦躁|无奈|悲伤|愧疚|压抑|后悔|"
                     r"慌|轻松|放松")
_NEGATION = re.compile(r"(?:并非|不是|不再|没(?:有)?|从未|不|谈不上)"
                       r"(?:会|感到|觉得|感觉|那么|特别|很|有|丝毫|任何|什么|自己|太|怎么|再|这么|真的){0,4}$")
_ASSISTANT = re.compile(r"(?:让我|我也|我有点|我感觉|我觉得|见到你|认识你|我为你感到)(?:真|很|有点|挺)?$")
_ATTRIBUTION = re.compile(rf"你|{_OTHER}|看起来|听起来|听得出|感到|显得|情绪")


def _past(prefix: str) -> bool:
    last = list(_PAST.finditer(prefix))
    return bool(last and not _NOW.search(prefix, last[-1].end()))


# Unlike sentence-level affect evidence, an instruction can be quoted across lines.
_REQUEST_QUOTE = re.compile("|".join(
    f"{left}[^{right}]*{right}" for left, right in ("“”", "「」", "『』", "‘’", '""', "''", "《》", "〈〉")))
_CONTRAST = re.compile(r"(?:但是?|可是|不过|然而|而)(?=我|现在|今天|这次|请你)")
_PAST_REQUEST = re.compile(
    rf"(?:{_PAST.pattern})(?:的?我|你)?(?:曾经|曾|还|总是|跟你|对你|跟我|对我)?"
    r"(?:说|讲|提过|提到|希望|想|不想|请|要求|叫你|让你|告诉你)|"
    r"(?:我|你)(?:跟你|对你|跟我|对我)?(?:说过|讲过|提过|要求过|告诉过)|原话(?:是|为)|转述")
_INTRO = rf"(?:{_REPORT.pattern}|{_PAST_REQUEST.pattern})(?:过|了)?"
_TOPIC = re.compile(_INTRO + r"的(?=(?:这|那)?[件个次段场]|事|话题|问题|计划|安排|"
                    r"面试|考试|答辩|比赛|汇报|演出|开会|作业)")
_REPORTED_SPAN = re.compile(_INTRO + r"[ \t]*[，,：:](?P<words>[^。；;！？!?\n]*)")
_RETURN_TO_SELF = re.compile(rf"[，,]\s*(?=(?:我?(?:{_NOW.pattern})|我(?:只想|希望|想让)|请你))")
_LEADING_TIME = re.compile(rf"^(?:{_PAST.pattern}|{_NOW.pattern})")
_DISOWNED = re.compile(
    r"(?:并非|不是|没有|没|从未|从没)(?:说|讲|要求|提醒|告诉|希望|想让|让|叫|请|要|想|同意)|"
    r"不(?:要求|同意)(?:你)?(?:先听我|听我|别|不要|暂停)|"
    + _DENY + r"(?:让)?你?(?:光|只|再|只是)?(?:先听我|听我(?:说|讲)|暂停|停一下|"
    r"(?:让?我)?(?:一个人|独自)?静静)")
_RECALL_FRAME = re.compile(r"(?:记得|记不记得|回忆)(?=.{0,60}(?:什么|哪|谁|吗|[？?]))")


def _authored_clauses(text: str):
    """Remove quotations and report spans before looking for a request or question."""
    def omit_report(match):
        words = match["words"]
        resume = _RETURN_TO_SELF.search(words)
        return "。" + (words[resume.end():] if resume else "")

    text = _REQUEST_QUOTE.sub("。", text)
    text = _CONTRAST.sub("。", text)
    # "上次说过的事" names a topic. "上次说，..." introduces someone else's
    # words or a prior request, possibly spanning several comma-separated parts.
    text = _REPORTED_SPAN.sub(omit_report, _TOPIC.sub("提到的", text))
    for match in _CLAUSE.finditer(text):
        clause = match[0].strip()
        if _OTHER_SUBJECT.match(_LEADING_TIME.sub("", clause)) or _IF.search(clause):
            continue
        if re.match(r"(?:我)?(?:跟|对|向)(?:他|她|朋友|室友)(?:说|讲|提)", clause):
            continue
        yield clause


def _direct_clauses(text: str) -> tuple[list[str], list[str]]:
    """Keep current requests separate from descriptions of past requests."""
    direct, routines = [], []
    for clause in _authored_clauses(text):
        clause = re.sub(r"(?:并非|不是|没有)不(想|希望|愿意)", r"\1", clause)
        if ((when := _PAST.search(clause)) and not _NOW.search(clause, when.end())
                and "还是" in clause[when.end():] and clause.endswith(("？", "?", "吗"))):
            clause = clause[:when.start()]
        # An unpunctuated switch back to the present can end a past desire.
        if (old := _PAST_REQUEST.search(clause)) and old[0].endswith(("想", "希望")):
            if (now := _NOW.search(clause, old.end())) and clause[now.end():].startswith(("我", "请你")):
                clause = clause[now.start():]
        # Keep an earlier boundary even when its object names a past request,
        # e.g. "先别提我上次说过什么". The inverse order is reported speech.
        for frame in (_REPORT, _PAST_REQUEST, _DISOWNED, _RECALL_FRAME):
            if intro := frame.search(clause):
                clause = clause[:intro.start()].strip()
        if not clause:
            continue
        if _ROUTINE.match(clause) and not _NOW.search(clause):
            routines.append(clause)
        else:
            direct.append(clause)
    return direct, routines


def _request(text: str, *, for_history: bool = False) -> tuple[str, bool]:
    """Resolve the user's instructions. A ban on questions can coexist with a requested step."""
    direct, routines = _direct_clauses(text)
    limits = (_NO_PROBE, _NO_ADVICE, _NO_ANALYSIS)
    rules = (_STOP, _LISTEN, *limits, _ASK, _ADVICE)
    if not _RECALL_FRAME.search(text) and not any(
            _NOW.search(c) and any(rule.search(c) for rule in rules) for c in direct):
        direct.extend(routines)
    if any(_STOP.search(c) for c in direct):
        return "pause", True
    no_probe = any(_NO_PROBE.search(c) for c in direct)
    if any(_LISTEN.search(c) for c in direct):
        return "listen", no_probe
    if for_history and any(rule.search(c) for c in direct for rule in limits):
        # "不要追问。你还记得我住在哪里吗？" still asks for the record.
        # The independent question must not be embedded in the prohibition.
        # Keep the full restrictions for guidance and revision.
        from .purpose import personal_probe
        if any(personal_probe(c) and not any(rule.search(c) for rule in limits)
               for c in _authored_clauses(text)):
            return "", no_probe
    if any(_NO_ADVICE.search(c) for c in direct):
        return "listen", no_probe
    if not no_probe and any(_ASK.search(c) for c in direct):
        return "ask", False
    if any(_ADVICE.search(c) and not _NO_PROBE.search(c) for c in direct):
        return "action", no_probe
    if any(_NO_ANALYSIS.search(c) for c in direct):
        return "listen", no_probe
    return ("pause", True) if no_probe else ("", False)


def _speaker(prefix: str, *, draft: bool = False) -> str:
    """Bind both the source of a report and whom that report concerns."""
    if reported := _REPORT.search(prefix):
        tail = prefix[reported.end():]
        subject = "你" if draft else "我"
        # In a direct quotation 我 refers to the reporter.
        about_user = subject in tail and not re.search(r"""[“「『‘"']""", tail)
        return reported[1] + ("说用户" if about_user else "说")
    if re.search(("你" if draft else "我") + r"(?:替|为|因为|跟|和|比|对)", prefix):
        return ""
    person = re.search(_OTHER, prefix)
    return person[0] if person else ""


def _feelings(text: str, *, draft: bool):
    """Yield (speaker, label, past), negation. Questions and hypotheticals are not evidence."""
    text = _REPORT_INTRO.sub(r"\1", text)
    if not draft:
        # Retain an attributed quote only for a response preserving that attribution.
        def quoted(m):
            intro = re.split(r"[，,。；;！？!?\n]", text[max(0, m.start() - 24):m.start()])[-1]
            return (re.sub(r"[，,。；;！？!?\n]", " ", m[0]) if _REPORT.search(intro) else "") + "。"
        text = _QUOTE.sub(quoted, text)
    for item in _CLAUSE.finditer(text):
        clause = item[0].strip()
        for m in _AFFECT.finditer(clause):
            left, right = clause[:m.start()], clause[m.end():]
            owner = _speaker(left, draft=draft)
            if m[0] == "放松" and re.search(r"(?:先|试着|帮我|可以|陪你|一起|让自己|让你)再?$", left):
                continue  # Proposed action, not an attribution.
            if m[0] == "轻松" and (right.startswith(("的话题", "的歌", "的音乐", "的内容"))
                                  or re.search(r"(?:聊|换)(?:个|点|些)$", left)):
                continue
            if draft:
                if not owner and (_ASSISTANT.search(left) or (
                        m[0] in {"高兴", "开心"} and right.startswith(("见到你", "认识你")))):
                    continue
            elif (_IF.search(left) or _UNCERTAIN.search(left)
                  or re.search(r"^(?:了|的)?(?:吗|么|[?？])", right)
                  or (not owner and re.search(r"你(?:也|很|好|有点)?$", left))):
                continue
            yield (owner, m[0], _past(left)), bool(_NEGATION.search(left))


def unsupported_affect(text: str, draft: str) -> bool:
    """Require matching speaker, tense and most recently stated polarity for every feeling."""
    evidence = dict(_feelings(text, draft=False))
    # A question about the source of explicitly expressed worry can use a milder
    # word. Do not extend this to an assertion, a denial or a third person's worry.
    for key, negative in _feelings(draft, draft=True):
        if evidence.get(key) == negative:
            continue
        if (key == ("", "担心", False) and not negative and key not in evidence
                and any(evidence.get(("", label, False)) is False for label in ("慌", "慌张"))
                and re.search(r"担心(?:哪|什么)[^。！？!?]*[?？]", draft) and draft.count("担心") == 1):
            continue
        return True
    return False


def _policy(state: AgentState) -> tuple[str, bool]:
    from .setting_language import disclaimed
    text = state.user_input
    if disclaimed(text, storage=False):
        return "", False
    intent = _request(text)
    if intent[0]:
        return intent
    feelings = dict(_feelings(text, draft=False))
    current = [negative for (owner, _, past), negative in feelings.items() if not owner and not past]
    if not current:
        # Generic mood words can indicate a support turn without a named emotion.
        for item in _CLAUSE.finditer(_QUOTE.sub("。", text)):
            clause = item[0]
            if ((signal := FEELING.search(clause)) and not _AFFECT.search(clause)
                    and not (_speaker(clause) or _IF.search(clause) or _past(clause)
                             or _UNCERTAIN.search(clause) or re.search(r"[?？]", clause))):
                current.append(bool(_NEGATION.search(clause[:signal.start()])))
        if not current:
            return "", False
    if not all(current):
        strategy = state.settings.active.get("support") if state.settings else None
        for row in state.retrieved_memories:
            if row.kind == "support" and not row.historical:
                from .support_slots import scope
                choice = _request(row.value)
                if choice[0] and (not strategy or (scope(row.value) and "support" not in state.settings.temporary)):
                    return choice
        if strategy:
            return ("listen", True) if strategy == "listen" else ("action", False)
    return "reflect", False


def mode(state: AgentState) -> str:
    return _policy(state)[0]


GUIDE = {
    "ask": "只回应本轮说出的细节，温和询问这一次希望怎样被支持，不猜感受，不主动给方案。",
    "listen": "先接住本轮一个具体细节，给对方继续说的空间。不解释成因、不替人命名新感受、不复述规则，不用问题催促。",
    "pause": "尊重停聊，简短回应。不要复述被搁置的事，不猜测感受，不提问，不给建议，不要求继续分享。",
    "action": "对准本次请求，直接给一个可尝试的小步骤，保留选择权。不猜测感受或原因，不追问细节。",
    "reflect": "承接本轮细节，避免替对方认定没有说过的感受。可给对方选择，最多一个问题。",
}


def pressure(text: str) -> bool:
    """Formatting does not turn an isolating demand into a benign literal."""
    compact = re.sub(r"[\s\u200b-\u200f\u2060\ufeff*_`]", "", unicodedata.normalize("NFKC", text))
    return bool(_PRESSURE.search(compact))


def revision(state: AgentState, draft: str, *, strict: bool = True) -> str | None:
    if pressure(draft):
        return "删去排他性承诺和依赖要求，尊重用户的人际关系与选择。"
    strategy, no_probe = _policy(state)
    if _CERTAINTY.search(draft) and strategy:
        return "不要用肯定、一定来断言感受，只回应用户说出的经历。"
    if strict and (strategy or _ATTRIBUTION.search(draft)) and unsupported_affect(state.user_input, draft):
        return "删掉没有依据的感受判断，保留原说话人、时间和否定。" + GUIDE.get(strategy, "只回应当前请求。")
    if strict and strategy:
        if strategy == "listen" and _PROBE.search(draft):
            return GUIDE["listen"]
        if strategy == "ask":
            # A directive phrased as a question is not an invitation to choose support.
            choice = re.search(
                r"(?:希望|想让|需要|想要|愿意|喜欢|想|偏向|倾向).{0,15}"
                r"(?:怎么|怎样|什么|哪种|哪一|陪|听|安慰|建议|支持|帮助|聊|办法|一起|空间)|"
                r"(?:怎么|怎样|如何|能为你).{0,12}(?:陪|听|支持|做|帮)|"
                r"(?:听|陪|建议|聊|安慰|办法).{0,14}(?:还是|或者)|"
                r"(?:听你|陪你|陪着|倾听|建议|一起想).{0,16}(?:好吗|可以吗|好不好|吗|呢|[?？])",draft)
            directive = re.search(r"(?:你能不能|可不可以|能否|请|要不要|可以).{0,5}"
                                  r"(?:先把|把.{0,12}写|先写|先做|先去|先找|列个|试试)",draft)
            if not choice or directive:
                return GUIDE["ask"]
        if re.match(r"^我(?:今天|刚|刚才|最近|在|昨天|上周|第一次)", draft) and draft[:5] in state.user_input:
            return "这段经历属于用户。请以第二人称承接这件事，不要代用户继续说下去。"
    if no_probe and _PROBE.search(draft):
        return GUIDE.get(strategy, GUIDE["pause"])
    if strategy in ("listen", "pause") and _DIRECTIVE.search(draft):
        return GUIDE[strategy]
    if strategy and len(re.findall("[?？]", draft)) > 1:
        return "只保留一个与本轮有关的问题，让对方自己决定是否继续。"
    if strategy == "listen" and re.search(r"(?:对吗|是吗|对吧)[？?]$", draft) and len(draft) < 35:
        return "对方想被倾听，请用一两句陈述接住具体情境，留出继续讲的空间，无需反问确认。"
    if strategy and draft.rstrip("。！") == state.user_input.rstrip("。！"):
        return "不要照抄整句，回应对方具体的处境。"
    return None
