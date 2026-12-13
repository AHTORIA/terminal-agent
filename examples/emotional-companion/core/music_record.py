"""Minimize the mock player's durable output, including legacy free-text receipts."""
from __future__ import annotations

import json
import re

_TRACK = {"放松": "舒缓钢琴", "开心": "轻快节奏", "自然": "柔和器乐"}
_WITHHELD = '{"name":"play_music","legacy":"旧回执含自由文本，详情已隐藏"}'


def category(request: str) -> str:
    # Never accept model-supplied personal data, memory or a guessed mood as the source.
    if re.search(r"紧张|焦虑|放松|平静|舒缓|轻音乐|calm|focus|anxious|stress", request, re.I):
        return "放松"
    if re.search(r"开心|兴奋|快乐|轻快|happy|upbeat", request, re.I):
        return "开心"
    return "自然"


def result(mood: str) -> str:
    return f"Mock 播放成功：{_TRACK[mood]}（曲风：{mood}）"


def safe(raw: str) -> str:
    """Allow only canonical receipts. Never synthesize an execution from damaged data."""
    try:
        item = json.loads(raw)
        name = item["arguments"]["mood"]
        if isinstance(name, str) and name in _TRACK and item == {
                "name": "play_music", "arguments": {"mood": name}, "result": result(name)}:
            # Do not pass the original string through. Duplicate JSON keys can conceal text.
            return json.dumps(item, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError, KeyError, UnicodeError, RecursionError):
        pass
    return _WITHHELD


def redact_old(db, uid: str) -> None:
    rows = db.execute("""SELECT turn_id,receipt FROM companion_tools
                       WHERE user_id=? AND name='play_music'""", (uid,)).fetchall()
    for turn, raw in rows:
        clean = safe(raw)
        if clean != raw:
            db.execute("""UPDATE companion_tools SET receipt=?
                        WHERE user_id=? AND turn_id=? AND name='play_music'""", (clean,uid,turn))
