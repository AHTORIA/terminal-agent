"""Purpose-specific information boundaries, decided before the first model request.

This is deliberately a partial routing policy. It only isolates self-contained turns.
A request to recall events requires a different evidence view. Neither branch may
override deletion or restore an unretained item.
"""
from __future__ import annotations

import re

_ASK = re.compile(r"哪|谁|什么|多少|何时|叫什么|怎样|怎么样|如何|变化|几[次点月号]|还记得")
_TIME = re.compile(r"刚才说|上次|那次|之前|当时|昨天|原先|最初|一开始|最早|第一次|那时|以前|"
                   r"提到|提过|说过|告诉过|[一二三四五六七八九十0-9]+[月年日号]")
_ATTRIBUTE = re.compile(r"名字|昵称|称呼|目标|住址|住哪|住在|工作地点|老家|生日|爱好|计划|打算|最喜欢|"
                        r"最爱|偏好|习惯|约定|心情|感受|情绪|搬家|搬到")
_FEELING_QUERY = re.compile(r"(?:什么|哪种|什么样的|怎样的)?(?:心情|感受|情绪|心态)|"
                            r"(?:当时|那次|那时|之前|第一次).{0,18}感觉(?:怎样|怎么样|如何)")
_HELP = re.compile(r"帮我(?:想|选|写|翻译|做|整理|安排|解释|分析)|怎么办|该怎么|给.{0,5}建议|怎么做")
_LISTEN = re.compile(r"听我|先听|想说完|想讲完|想继续说|想继续讲|想把.{0,12}[讲说]完|想倾诉|陪我听|"
                     r"陪着?我就好|先别出主意|(?:先别|不想|不要|不用|别|不需要).{0,7}"
                     r"(?:问|安慰|建议|办法|指导|分析|劝|追问|解释|解决|出主意|教我)")
_MOOD = re.compile(r"疲惫|累了|难受|难过|失落|紧张|焦虑|开心|兴奋|失望|不安|开心|伤心|难受|"
                   r"失眠|生气|委屈|沮丧|崩溃|低落|担心|害怕|烦恼|压力|不开心|高兴|心情")
_SCOPE_STOP = re.compile(r"先不聊|不想聊|别(?:再)?提|不要(?:再)?提|换个话题|先不谈|到此为止|不想再说")
_SELF_CONTAINED = re.compile(r"翻译(?:成|为)|把[「“\"].{1,180}[」”\"](?:译|翻)|(?:帮我|请)计算[0-9０-９]")
_FOLLOWS = re.compile(r"前面|刚才你|刚才说的|刚才提到|前面说的|上面|如前|那个|那件|那个人|从前|"
                      r"还记得|我们聊过|根据之前|接着上次|沿用|继续刚才|你说的|刚刚说|关于这件事")
_THIRD_PERSON = re.compile(r"(?:他|她|别人|室友|朋友|老师|同事|同学)(?:跟我|对我|之前|刚才)?(?:说|问|写|告诉)|"
                           r"帮我分析|这句话|转述|原话|什么语气")
_NUMERIC = re.compile(r"(?:不超过|至多|最多|少于|限制在|控制在|不多于)?\s*\d{1,5}\s*(?:个)?字(?:内|以内)?")


def personal_probe(text: str) -> bool:
    """One user-visible meaning of autobiographical recall for lookup and reply."""
    if _THIRD_PERSON.search(text) or not _ASK.search(text):
        return False
    if _HELP.search(text) and not re.search(r"记得|说过|提过|提到|告诉过|什么变化|哪些变化", text):
        return False
    if "记得" in text and ("我" in text or _TIME.search(text)):
        return True
    if not re.search(r"我|我们", text):
        return False
    if re.search(r"我(?:们)?.{0,12}(?:在哪|几点|和谁|叫什么|最喜欢|第一次|当时|最初|最早|现在住|提过|说过)", text):
        return True
    if _TIME.search(text) and (re.search(r"我.{0,32}(?:什么|谁|怎样|哪|感受|几[点号月]|多少|何时)", text)
                               or _ATTRIBUTE.search(text)):
        return True
    return bool(_ATTRIBUTE.search(text) and re.search(r"我的|我现在|我目前|我定|我对|我给|我有|我最|我当", text)
                and re.search(r"是什么|是哪些|是哪|叫什么|什么变化|哪些变化|如何变|怎么变|分别|还记得", text))


def seeks_affect(text: str) -> bool:
    return bool(_FEELING_QUERY.search(text) and _ASK.search(text)
                and not re.search(r"怎么(?:缓解|改变|处理|面对|改善)|怎么办|如何(?:面对|调节|应对)", text))


def standalone(text: str) -> bool:
    """Conservative pre-plan route. Never ask a language model to decide which secrets it may see."""
    if _THIRD_PERSON.search(text):
        return False
    if _SCOPE_STOP.search(text):
        return True
    if personal_probe(text) or _FOLLOWS.search(text) or "《" in text:
        return False
    if _SELF_CONTAINED.search(text):
        return True
    if _LISTEN.search(text):
        return True
    if _MOOD.search(text) and not _HELP.search(text):
        return bool(re.search(r"我|今天|现在|这会|这次|有点|刚刚|真[是的]|特别|好[累烦]", text))
    return False


def isolated(text: str, ablate: str = "") -> bool:
    return ablate not in {"projection", "writer_projection"} and standalone(text)


def redact_history(text: str, ablate: str, *, writing=False) -> bool:
    if ablate == "writer_projection":
        return writing and standalone(text)
    return isolated(text, ablate)


def style_capsule(style_rows) -> str:
    """Whitelist only a numeric length constraint. No identifiers, free text or labels."""
    for row in style_rows:
        if row.key != "reply_length" or row.historical:
            continue
        if found := _NUMERIC.search(row.value):
            return found[0]
        if "简短" in row.value:
            return "简短"
    return ""
