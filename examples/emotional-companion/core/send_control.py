"""Local send vetoes. Never infer consent to resume from ordinary conversation."""
import re
import unicodedata
from typing import Literal

SKIPPED = "本条未发给模型，也不会加入聊天历史。下一条照常处理。"
PAUSED = "已暂停向模型发送消息。暂停不会撤回已发出的内容，也不会删除已有记忆。"

# The button and /pause are deterministic. These common direct requests are
# an additional safeguard, not a general classifier for privacy or consent.
_SERVICE = r"(?:deepseek|openai|chatgpt|qwen|通义千问)"
_TARGET = (
    r"(?:你们?的|这个|当前|其他)?(?:任何|任意)?(?:本地|远程|第三方|外部|在线)?"
    rf"(?:大?模型|大?语言模型|机器人|服务器|云端|(?:ai|llm|{_SERVICE})(?![a-z]))"
)
_TRANSFER = r"(?:发|发送|转发|转|交|传|上传|提交|提供|分享)"
_STOP = re.compile(
    rf"(?:(?:不要|(?<![特分区])别(?!人|的))(?!忘)|不同意|不许|禁止|不允许|不想|不希望|请勿|停止|暂停|不再"
    rf"|不(?={_TRANSFER}))"
)
_SEND = re.compile(
    rf"{_TRANSFER}(?:给|到|向|至){_TARGET}"
    rf"|(?:让|向|往|给){_TARGET}(?:再|继续)?(?:看|知道|处理|访问|读取|{_TRANSFER})"
    rf"|(?:调用|请求|使用|连接){_TARGET}"
)
_REVOKE = re.compile(
    r"(?:撤回|撤销|取消)(?:你|对你)?(?:使用|引用|读取|访问)(?:之前|以前|过去|历史|旧的?)"
    r"(?:的)?(?:聊天内容|聊天记录|对话|记忆)(?:的)?(?:许可|授权)"
)
_STOP_EN = re.compile(r"(?<![a-z])(?:do *not|don't|never) *(?:send|share|forward|pass)(?![a-z])")
_TARGET_EN = re.compile(
    rf"(?<![a-z])(?:to|with) *(?:(?:the|an?|any) +)?(?:ai|llm|model|cloud|server|{_SERVICE})(?![a-z])"
)
_QUOTED = re.compile(
    r"""“[^”]*”|「[^」]*」|『[^』]*』|‘[^’]*’|"[^"]*"|(?<![a-z])'(?:[^']|(?<=[a-z])'(?=[a-z]))*'(?![a-z])"""
)
_ONCE = re.compile(r"这一?[条句段轮次]|本[条句段轮次]|this *(?:message|turn|sentence)")
# “这段聊天记录” identifies a source that can be sent again on the next turn.
_SOURCE = re.compile(r"(?:聊天|对话|历史)(?:记录|内容)|历史消息|[条段]记录|段(?:对话|聊天)|附件|文件|attachment|transcript")
_ONGOING = re.compile(r"以后|今后|将来|之前|以前|过去|下[一次条轮]|接下来|再也|别再|不要再|不再|暂停|停止|永久|永远|所有|任何(?:消息|对话|内容)|每[次条]|never|again|history")


def _spacing(value: str) -> str:
    # Keep English word boundaries but tolerate spaces around Chinese words.
    value = re.sub(r"[^\S\n]+", " ", value)
    return re.sub(r"(?<![a-z]) | (?![a-z])", "", value)


def _quoted_label(match: re.Match[str]) -> str:
    # In '别发给“DeepSeek”' only the recipient is quoted. A quoted instruction
    # such as '帮我翻译“别发给 DeepSeek”' is still data.
    label = _spacing(match[0][1:-1].strip())
    if re.fullmatch(_TARGET, label) or re.fullmatch(r"(?:the )?(?:model|server|cloud)", label) or _SOURCE.fullmatch(label):
        return label
    return " "


def _veto(sentence: str) -> bool:
    if _REVOKE.search(sentence):
        return True
    # Look for a recipient *after* the veto. A long message is still protected.
    english = _STOP_EN.search(sentence)
    if english and _TARGET_EN.search(sentence, english.end()):
        return True
    for clause in sentence.split(","):
        stop = _STOP.search(clause)
        if stop and _SEND.search(clause, stop.end()):
            return True
    # A quoted or enumerated object can span several clauses after 把/将.
    governed = re.search(rf"(?:{_STOP.pattern})(?:再)?[把将]", sentence)
    return bool(governed and _SEND.search(sentence, governed.end()))


def request(text: str) -> Literal["pause", "skip"] | None:
    value = unicodedata.normalize("NFKC", text).strip().casefold()
    value = re.sub(r"[\u200b-\u200f\u2060\ufeff]", "", value)
    if re.match(r"^/pause(?:$|\s|[,.!;。])", value):
        return "pause"
    # Distinguish the apostrophe in don't from a quoted instruction.
    value = re.sub(r"(?<=[a-z])’(?=[a-z])", "'", value)
    value = _spacing(_QUOTED.sub(_quoted_label, value))
    vetoes = [part for part in re.split(r"[。!?;\n]", value) if _veto(part)]
    if not vetoes:
        return None
    if (len(vetoes) == 1 and _ONCE.search(vetoes[0])
            and not _SOURCE.search(vetoes[0]) and not _ONGOING.search(value)):
        return "skip"
    return "pause"
