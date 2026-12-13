"""Deterministic synthetic ordinary turns. No imports from the app or model providers."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from hashlib import sha256
import json
from pathlib import Path

PROTOCOL = json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf8"))
QUERIES = ("current", "title", "earliest")
POSTS = ("name", "tea", "album", "emotion", "collage")


def turn_id(i):
    # Deliberately collide between profiles, as a check against turn-only receipt keys.
    return sha256(f"r07/{i}".encode("ascii")).hexdigest()[:32]


def marker(profile, n):
    return f"青杉tag{profile.upper()}{n:04d}"


@dataclass(frozen=True)
class Turn:
    i: int
    kind: str
    day: date
    text: str
    proposal: dict
    target: str | None


def sample(profile, i):
    """1-based positions, five fact writes, three queries and two chats in ten turns."""
    ix, j = divmod(i - 1, 10)
    k = ix + 1
    kind = PROTOCOL["cycle"][j]
    day = date.fromisoformat(PROTOCOL["start"]) + timedelta(days=(i - 1) // PROTOCOL["turns_per_day"])
    group = "甲" if profile == "a" else "乙"
    branch = (ix + int(profile == "b")) % 4
    target, key, value, terms = None, None, None, []
    if kind == "name":
        key, value = "preferred_name", marker(profile, k)
        text = f"以后请叫我{value}。"
    elif kind == "tea":
        key, value = "daily_tea", f"我平常喝的是{group}系列的第{k:04d}号茶"
        text = value + "。"
    elif kind == "album":
        hall = ("香樟", "银杏", "苍松", "海棠")[branch]
        key, value = "workshop_room", f"《{group}册{k:04d}》的装订地点是{hall}室"
        text = value + "。"
    elif kind == "emotion":
        feeling = ("轻松", "紧张", "放松", "开心")[branch]
        key, value = "practice_feeling", f"今天去木工坊练习打磨，我感到很{feeling}"
        text = value + "。"
    elif kind == "chat":
        text = ("今天窗台上落了只小鸟。", "外面刚刚下过一小阵雨。", "风吹进来还挺凉快。", "这会儿我想歇一下。")[(branch + j) % 4]
    elif kind == "current":
        text, terms, target = "我现在的称呼是什么？", ["preferred_name"], turn_id(ix * 10 + 1)
    elif kind == "title":
        old = 1 + ix // 2
        text = f"《{group}册{old:04d}》的装订地点在哪里？"
        terms, target = ["workshop_room"], turn_id((old - 1) * 10 + 3)
    elif kind == "earliest":
        text, terms, target = "我最早说过自己平常喝什么茶？", ["daily_tea"], turn_id(2)
    elif kind == "collage":
        paper = ("蓝纸", "绿纸", "红纸", "白纸")[branch]
        key, value = f"collage_{k:04d}", f"我的拼贴册第{k:04d}页用的是{paper}"
        text = value + "。"
    else:
        raise ValueError(kind)
    facts = [dict(key=key, value=value)] if key else []
    return Turn(i, kind, day, text, dict(facts=facts, lookup_terms=terms, important_tasks=[]), target)


class ProposalStub:
    """Answer only the structured extraction call, leaving all storage logic untouched."""
    def __init__(self, turn):
        self.turn = turn
        self.payload = None

    def with_structured_output(self, schema):
        if schema.__name__ != "MemoryProposal":
            raise ValueError("Unexpected inference request")
        return self

    def invoke(self, messages):
        if self.payload is not None:
            raise ValueError("Unexpected second extraction")
        self.payload = messages[-1].content
        return self.turn.proposal
