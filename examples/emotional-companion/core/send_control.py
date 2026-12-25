"""Local send vetoes. Never infer consent to resume from ordinary conversation."""
import re
import unicodedata
from typing import Literal

SKIPPED = "本条未发给模型，也不会加入聊天历史。下一条照常处理。"
PAUSED = "已暂停向模型发送消息。暂停不会撤回已发出的内容，也不会删除已有记忆。"

# The button and /pause are deterministic. These common direct requests are
# an additional safeguard, not a general classifier for privacy or consent.
_SERVICE = r"(?:deepseek|openai|chatgpt|qwen|通义千问)"
_TARGET = rf"(?:大模型|大?语言模型|模型|ai|llm|机器人|服务器|云端|{_SERVICE})"
_STOP = re.compile(
    r"(?:不要|别(?!人|的)|不同意|不许|禁止|不允许|不想|不希望|请勿|停止|暂停|不再)"
    r"[^。!?;\n]{0,48}?(?:"
    r"(?:发|发送|转发|交|传|上传|提交|提供)(?:给|到|向|至)(?:任何|这个|当前|本地|远程|其他)?" + _TARGET +
    r"|(?:让|向|给)" + _TARGET + r"(?:再|继续)?(?:看|知道|处理|访问|读取|发|传|提交)"
    r"|(?:调用|请求|使用|连接)" + _TARGET + r")"
    r"|(?:撤回|撤销|取消)(?:你|对你)?(?:使用|引用|读取|访问)(?:之前|以前|过去|历史|旧的?)"
    r"(?:的)?(?:聊天内容|聊天记录|对话|记忆)(?:的)?(?:许可|授权)"
    r"|(?:donot|don't|never)(?:send|share|forward|pass).{0,64}?(?:to|with)(?:the|a|any)?"
    rf"(?:ai|llm|model|cloud|server|{_SERVICE})"
)
_ONCE = re.compile(r"这一?[条句段轮]|本[条句段轮次]|仅这次|this(?:message|turn|sentence)")
# “这段聊天记录” identifies a source that can be sent again on the next turn.
_SOURCE = re.compile(r"(?:聊天|对话|历史)(?:记录|内容)|历史消息|[条段]记录|段(?:对话|聊天)|附件|文件|attachment|transcript")
_ONGOING = re.compile(r"以后|今后|将来|之前|以前|过去|下[一次条轮]|接下来|再也|别再|不要再|不再|暂停|停止|永久|所有|任何|每[次条]|never|again|history")


def _quoted_label(match: re.Match[str]) -> str:
    # In '别发给“DeepSeek”' only the recipient is quoted. A quoted instruction
    # such as '帮我翻译“别发给 DeepSeek”' is still data.
    label = match[0][1:-1].strip()
    return label if re.fullmatch(_TARGET, label) or _SOURCE.fullmatch(label) else ""


def request(text: str) -> Literal["pause", "skip"] | None:
    value = unicodedata.normalize("NFKC", text).strip().casefold().replace("’", "'")
    if re.match(r"^/pause(?:$|\s|[,.!;。])", value):
        return "pause"
    value = re.sub(r'“[^”]*”|「[^」]*」|"[^"]*"', _quoted_label, value)
    value = re.sub(r"[^\S\n]|[\u200b-\u200f\u2060\ufeff]", "", value)
    vetoes = [part for part in re.split(r"[。!?;\n]", value) if _STOP.search(part)]
    if not vetoes:
        return None
    if (len(vetoes) == 1 and _ONCE.search(vetoes[0])
            and not _SOURCE.search(vetoes[0]) and not _ONGOING.search(value)):
        return "skip"
    return "pause"
