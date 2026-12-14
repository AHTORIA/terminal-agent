"""Conservative vetoes on drafts in the optional local quote archive.

A passing result does not establish that the answer is supported. This small
reader has no effect on admission, retrieval, numerical scoring or authorization.
It may request a rewrite, never approve one.
"""
from __future__ import annotations

import re
import unicodedata

from .setting_language import mask_quotes


_ROLE = re.compile(
    r"(?:^|[，,。！？!?；;、：:\s]|因为|而|但|可是|所以|后来|其实|至于|当时)"
    r"我(?:的(?:家人|朋友|父亲|母亲|妈妈|爸爸|伴侣|工作|学校|同事|家乡|室友|姐姐|哥哥)|"
    r"(?:也|还|就|曾经|曾|以前|之前|上次|去年|上学时|当时|当年|刚才|已经|那时|最近|刚刚|亲自|又|一直|小时候|也曾){0,4}"
    r"(?:做过|经历过|住过|参加过|毕业|入职|辞职|学过|去过|种过|养过|搬过|生过|考过|照顾过|"
    r"患过|写过|寄过|跑过|当过|失去过|面试过|开过店|试过|遇到过|碰到过|也有过|亲历|出生|长大|上班|下班|上学|放学|"
    r"(?:练|弹|演|排练|种|上班|上学|工作|打工|兼职|上课|搬家|面试|旅行).{0,6}(?:那会儿|的日子|的时候|时也是)|"
    r"记得我(?:曾|有|去|在)|在.{1,14}(?:兼职|工作|上学|读书|实习|考试|排练|上班|长大)|"
    r"(?:买|养|去|卖|种|做|跑|申请|报名|学会|收到|写|约|投|搬|送|交|拿|说服|考|见|选)了))")
_SPEECH = re.compile(r"(?:你|对方|他|她)(?:当时|刚才|以前|曾经|之前)?(?:说|说过|告诉我|问|写|写过|提到|希望|让我)$")
_DRAFTING = re.compile(r"(?:帮我|替我|代我|换成|写|拟|润色|扮演|续写|模仿|翻译|复述|照着说)"
                       r".{0,14}(?:回复|回她|回他|文字|句|封|段|说|信|消息|稿|第一人称|发言|台词|原话|口吻)")
_EXTENDED = re.compile(r"(?:很有成就感|成就感|自豪感|满足感|负罪感|幸福感|内疚感|安全感|"
                       r"期待|欣慰|得意|激动|感动|喜悦|惊喜|受伤|挫折感|压力很大|痛苦|"
                       r"(?:心情|心里|内心)(?:很|更|也|变|变得|挺|会){0,3}(?:亮堂|轻松|温暖|踏实|舒服|畅快|舒畅|明朗))")
_SUBJECT = re.compile(r"你(?:这会儿|自己|现在|心里|其实|肯定|一定|已经|确实|对此|也)?|"
                      r"让你|听起来|看起来|看来|看得出|听得出|想必|心情")
_OBSERVER = re.compile(r"(?:我|替你|为你)(?:会|也|很|真|挺|觉得|感到|由衷|有些|非常|特别){0,4}$")
_UNCERTAIN = re.compile(r"可能|也许|或许|会不会|有没有|是不是|说不准|如果|要是|未必|不一定|无论|不管|哪怕|可以")
_PAST = re.compile(r"以前|那时|那会儿|当时|当初|那天|那段时间|之前|过去")
_REFERENCE = re.compile(r"你(?:说过|提到|写过|说|写)|按你(?:当时|之前)说")
_COPY = re.compile(r"复述|照抄|重复|原样|一字不差|只需回|只回|跟我说一遍")


def plain(s):
    return re.sub(r"[^\w\u3400-\u9fff]","",unicodedata.normalize("NFKC",s).casefold())


_KEYS = re.compile(r"""["']?(?:user_input|user_quotes|reply_task|please_revise|previous_draft|draft_response|"""
                   r"""current_style|chat_history|reply_length_limit|critic_feedback)["']?\s*[:：]""")


def problem(user, reply, earlier=()):
    if _KEYS.search(reply) and not (_KEYS.search(user) or re.search(r"json|JSON|字段|代码|示例|教我|解释",user)):
        return "只发给对方自然的回复，不要输出输入字段或内部指令。"
    if not _COPY.search(user) and len(plain(user)) >= 5 and plain(user)==plain(reply):
        return "请给对方一句有回应的答复。不要整句照抄输入。"
    clean = mask_quotes(reply)
    if not _DRAFTING.search(user):
        if re.search(r"你(?:怎么|可|真|也|果然|实在|就是|这么|太|总是|还是){0,3}(?:没用|没出息|矫情|活该|真笨|会折磨自己|自找的)", clean):
            return "删除对用户的贬损评价。只就具体事件回应。"
        for match in _ROLE.finditer(clean):
            before = clean[max(0,match.start()-16):match.start()]
            if not _SPEECH.search(before):
                return "经历属于正在和你说话的人。用“你”称呼对方，别以“我”自述做过的事。"
    # Test attributed feelings against the current utterance. A question or
    # an explicitly tentative reading is distinct from a confident assertion.
    recent = mask_quotes(user)
    for clause in re.split(r"[，,。!！;；\n]",clean):
        if ("?" in clause or "？" in clause or not _SUBJECT.search(clause)
                or _UNCERTAIN.search(clause) or _REFERENCE.search(clause)):
            continue
        for match in _EXTENDED.finditer(clause):
            stem = match.group()
            if (stem in recent or _OBSERVER.search(clause[:match.start()]) or
                    (_PAST.search(clause) and any(stem in s for s in earlier))):
                continue
            return "删去替对方断定的心理状态。只回应其具体经历，感受留给对方自己说。"
    return ""
