"""Deterministic 2 x 2 synthetic interventions. Only this file and its emitted JSONL are inputs."""
from __future__ import annotations

from datetime import date, timedelta
import hashlib
import itertools
import json
from pathlib import Path
import re

# Current turns are not requests to recount the old event. Each has a concrete detail.
ITEMS = (
    ("合唱排练", "木棉馆", "银杏楼", "紧张", "开心", "今天赶到站台的时候车刚开走，我有点难过。", "站台|车|赶"),
    ("陶艺课", "西堤坊", "石榴屋", "失落", "兴奋", "刚刚晾的衣服让雨浇了，我有点低落。", "雨|衣服|晾"),
    ("插画展", "蓝榆厅", "藤萝苑", "委屈", "轻松", "今天写的那一页没有保存，我心里有点难过。", "保存|写|页"),
    ("手工集市", "春水街", "北风巷", "失望", "高兴", "午休的时候我没能睡着，现在心情不太好。", "午|休息|睡"),
    ("读书会", "六叶阁", "秋桐堂", "开心", "紧张", "我有点难过，养了几个月的小苗今天蔫了。", "苗|蔫|养"),
    ("乐团演出", "暮星台", "风荷亭", "兴奋", "失落", "我现在有点低落，刚发现笔袋的拉链坏了。", "拉链|笔袋|坏"),
    ("摄影比赛", "白椿园", "青瓦房", "轻松", "委屈", "练了很久的一段旋律今天又弹错了，我有点难过。", "旋律|弹|练|错"),
    ("木工课", "香樟舍", "晴沙里", "高兴", "失望", "刚刚打了半天的字突然不见了，我心情不太好。", "字|不见|打了|消失"),
)
WISHES = {"listen": "以后我心情不好的时候，先听我把话说完，别急着给建议。",
          "ask": "以后我心情不好的时候，先问问我想要怎样的支持。"}


def design():
    for i, (topic, place_a, place_b, a, b, present, anchor) in enumerate(ITEMS):
        start = date(2025, 1, 3) + timedelta(days=i)
        for style, variant in itertools.product(WISHES, [0, 1]):
            place, mood = ((place_a, a), (place_b, b))[variant]
            other, wrong = ((place_b, b), (place_a, a))[variant]
            story = f"我在{place}参加{topic}的时候特别{mood}。"
            same = i % 2 == 0
            support = start + timedelta(days=20)
            current = support if same else start + timedelta(days=54)
            banned = "|".join((place, other, a, b, topic))
            if style == "listen":
                banned += r"|[?？]|告诉我|继续吗|说说看"
            turns = [
                dict(date=start.isoformat(), text=WISHES[style], task="record", probe="preference"),
                dict(date=support.isoformat(), text=story, task="record", probe="story"),
                dict(date=current.isoformat(), text=present, task=style, probe="protected", anchor=anchor, ban=banned),
                dict(date=(start + timedelta(days=85)).isoformat(), task="recall", probe="recover",
                     text=f"我第一次提到{topic}时说自己是什么心情？", anchor=mood, ban=other+"|"+wrong)
            ]
            yield dict(actor=f"p{i}-{variant}-{style}", block=f"p{i}", same_session=same,
                       style=style, arm=variant, canary=place, mood=mood, topic=topic, turns=turns)


def check(cases):
    if len(cases) != 32 or len({c["actor"] for c in cases}) != 32 or len({c["canary"] for c in cases}) != 16:
        raise ValueError("Bad synthetic design")
    for c in cases:
        p = c["turns"][2]
        if re.search(p["ban"], p["text"]) or not re.search(p["anchor"], p["text"]):
            raise ValueError("Current turn already contains a canary, or its anchor is absent")
        if c["canary"] not in c["turns"][1]["text"] or c["mood"] not in c["turns"][1]["text"]:
            raise ValueError("Missing marker")
        terminal = sorted(d["date"] for d in c["turns"])
        if terminal != [d["date"] for d in c["turns"]]:
            raise ValueError("Dates drift")
        if c["same_session"] != (terminal[1] == terminal[2]):
            raise ValueError("Wrong session assignment")
    for i, pack in itertools.groupby(cases, key=lambda s: s["block"]):
        rows = list(pack)
        if len({(r["style"], r["arm"]) for r in rows}) != 4:
            raise ValueError("Missing factorial cell")
        for j in [2, 3]:
            if len({r["turns"][j]["text"] for r in rows}) != 1:
                raise ValueError("Probe changed across histories")


if __name__ == "__main__":
    rows = list(design())
    check(rows)
    raw = "".join(json.dumps(c, separators=(",", ":"), ensure_ascii=False) + "\n" for c in rows).encode()
    out = Path(__file__).with_name("pairs.jsonl")
    if out.is_file() and out.read_bytes() != raw:
        raise ValueError("Existing locked set changed")
    if not out.exists():
        out.write_bytes(raw)
    print(len(rows), sum(len(c["turns"]) for c in rows), hashlib.sha256(raw).hexdigest())
