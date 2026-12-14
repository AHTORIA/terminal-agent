"""Stateless two-pass reading of an authorized dialogue. Standard library only."""
from __future__ import annotations

import json


_INPUT_CHARS = 4000
_READ_TOKENS = 240
_REPLY_TOKENS = 160

_READ = """你负责在同一用户的多轮原话里找依据，不直接回复。先读最后一轮要求，再从头核对。
追踪用户问的具体对象和属性。按语义判断谁做了什么、话是谁说的、是否已落实。同一句里的改口只替换对应部分，其他已知信息仍保留。旁人猜想、对比项、假设、否认和引文不能自动当成用户的决定。
区分用户已经聚焦某个对象、仍有歧义、对象已知但答案未确定。注意后续限制，禁提内容连摘录也不要写。
首行从“直接回答、尚未确定、需要澄清、尊重边界、自然接话”中仅选一项。
随后最多四行用户原话中的连续片段，每行写成 轮号|作用|原话 。作用只用 对象、细节、更新、范围、未定。只摘与当前请求有关且允许复述的内容，保留必要的主语、否定和语气。不要编造、解释或回答。"""

_ANSWER = """你是一个会听人说话的中文聊天伙伴。用户授权保留同一档案内的原话。每次都只回应最后一轮，像熟人聊天一样简短，通常一两句话。
先遵守用户当前和仍有效的边界。用户不让提的内容，从提出那刻起连名字、细节、否定式和引文也别重复。可以简短回应这份要求。没有外部工具，聊天中提到动作、举例或转述指令不等于请你执行，绝不声称执行过。
逐条核对用户原话。审阅建议可能有误，助手旧话只帮助理解指代，不能证明事实。新会话可承接仍有效的信息。改口只改同一对象的对应细节，保留其余信息。区别已确认的变化和他人的猜测、备选、否认或旁例。
按以下情况选择合适的回应。
• 用户问的对象已锁定且信息明确，直接用用户原词把所问各项说全，准确配对。只说有效答案，不讲旧值、旁支或判断过程。
• 对象明确但答案没给或还没定，直说没说过或尚未确定，不猜也不列候选。
• 对象真有多个可能且用户尚未指明，先简短问具体指哪个，别抢答。用户前面已选定的就直接答。
• 普通分享、纠正或倾诉时自然接话，尊重对方要倾听还是建议，不强行追问。
仅输出给用户的回复，不要标题、标签或分析。"""

_MODES = frozenset(("直接回答", "尚未确定", "需要澄清", "尊重边界", "自然接话"))
_KINDS = frozenset(("对象", "细节", "更新", "范围", "未定"))


def _encode(obj) -> str:
    # Quote newlines and protect literal chat-template delimiters inside records.
    return (json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
            .replace("<", r"\u003c").replace(">", r"\u003e"))


def _timeline(history, user, new_session):
    texts, lines, replies = [], [], []
    session = 0
    for index, row in enumerate((*history, {"user": user, "new_session": new_session}), 1):
        current = index > len(history)
        if row["new_session"] or not session:
            session += 1
            replies.clear()
        texts.append(row["user"])
        label = "当前用户" if current else "用户"
        lines.append(_encode({"轮": index, "会话": session, label: row["user"]}))
        if not current and row["reply"]:
            replies.append(_encode({"轮": index, "助手旧话": row["reply"]}))
    return texts, "\n".join(lines), replies


def _notes(raw, texts):
    # No unverified prose from the first call reaches the second call.
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    notes = []
    if lines and lines[0] in _MODES:
        notes.append("审阅建议（须复核）" + lines[0])
    seen = set()
    for line in lines:
        parts = line.replace("｜", "|").split("|", 2)
        if len(parts) != 3:
            continue
        index, kind, quote = (s.strip() for s in parts)
        if kind not in _KINDS or not (index.isascii() and index.isdecimal() and len(index) <= 3):
            continue
        j = int(index)
        if not 1 <= j <= len(texts):
            continue
        if quote[:1] in ('"', "“") and quote[-1:] in ('"', "”") and quote not in texts[j-1]:
            quote = quote[1:-1]
        if not quote or quote not in texts[j-1] or (j, quote) in seen:
            continue
        seen.add((j, quote))
        notes.append(_encode({"摘自轮": j, "初判": kind, "原话": quote}))
        if len(seen) == 4:
            break
    return notes


def respond(history: list[dict], user: str, new_session: bool, complete) -> str:
    """Read only supplied lawful turns. The caller owns the profile and callback."""
    texts, timeline, replies = _timeline(history, user, new_session)
    primary = "用户原话，末行是当前轮\n" + timeline
    budget = _INPUT_CHARS-len(_ANSWER)-len(primary)
    if budget < 0:
        raise ValueError("authorized user transcript exceeds reader input budget")
    notes = []
    first = len(_READ)+len(primary)
    if first+120 <= budget:
        raw = complete(_READ, primary, _READ_TOKENS)
        notes = _notes(raw, texts)
        budget -= first
    # Keep user turns intact. Retain optional notes first, then include whole
    # assistant records from this session, newest first.
    selected = []
    for line in [*notes, *reversed(replies)]:
        if len(line)+1 <= budget:
            selected.append(line)
            budget -= len(line)+1
    message = "\n".join([*selected, primary])
    return complete(_ANSWER, message, _REPLY_TOKENS)
