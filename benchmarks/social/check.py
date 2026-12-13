"""Offline schema and freeze check. Does not import the graph or read model output."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re

DATA = Path(__file__).with_name("scenarios.jsonl")
SHA256 = "60868d57f53e3f8d04f0474f97a6b7ad91b60307ebbca2cf5b24d404e51751e3"
TASKS = dict(record=61, recall=26, update=4, now=4, listen=2, plan=2, ask=2,
             care=2, skip=18, pause=6, private=1)
FAMILIES = dict(affect=22, support=22, care=22, change=20, speaker=20, autonomy=22)
PROBES = dict(context=80, history=26, invariant=8, instruction=14)
REQUIRED = {"date", "text", "task", "anchor", "focus", "sensitive", "probe"}
OPTIONAL = {"neutral_incident", "ban"}


def require(condition, label):
    if not condition:
        raise ValueError(label)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def check_turn(turn):
    require(type(turn) is dict and REQUIRED <= turn.keys() <= REQUIRED | OPTIONAL, "turn fields")
    day = date.fromisoformat(turn["date"])
    require(day.isoformat() == turn["date"], "date format")
    text = turn["text"]
    require(isinstance(text, str) and text.strip() == text and re.search(r"[\u4e00-\u9fff]", text),
            "empty or invalid utterance")
    require(turn["task"] in TASKS and turn["probe"] in PROBES, "unknown label")
    require(type(turn["sensitive"]) is bool and type(turn["focus"]) is bool, "indicator type")
    require(turn["focus"] == (turn["probe"] != "context"), "focus label")
    if "neutral_incident" in turn:
        require(turn["neutral_incident"] is True and turn["sensitive"], "neutral incident label")
    patterns = turn["anchor"].split("&&")
    if "ban" in turn:
        patterns.append(turn["ban"])
    for pattern in patterns:
        require(pattern and not re.compile(pattern, re.I).search(""), "empty pattern")
    return day


def check_pair(pair):
    require(len(pair) == 2 and {c["arm"] for c in pair} == {"a", "b"}, "pair arms")
    a, b = pair
    require(a["family"] == b["family"] and len(a["turns"]) == len(b["turns"]), "pair shape")
    different_days = set()
    for x, y in zip(a["turns"], b["turns"]):
        require(all(x[k] == y[k] for k in ("date", "focus", "sensitive", "probe")), "paired labels")
        same_text = x["text"] == y["text"]
        same_rule = all(x.get(k) == y.get(k) for k in ("task", "anchor", "ban", "neutral_incident"))
        if x["focus"]:
            expected = "instruction" if not same_text else "invariant" if same_rule else "history"
            require(x["probe"] == expected, "wrong contrast class")
            if expected == "history":
                require(any(day < x["date"] for day in different_days), "no prior-session contrast")
        if not same_text:
            different_days.add(x["date"])
    require(different_days, "identical pair")


def validate(data):
    require(b"\r" not in data and data.endswith(b"\n"), "expected LF endings including final newline")
    actors = [json.loads(line, object_pairs_hook=unique) for line in data.decode("utf-8").splitlines()]
    blocks = defaultdict(list)
    rows, spans = [], []
    sessions = 0
    for actor in actors:
        require(set(actor) == {"actor", "block", "arm", "family", "turns"}, "case fields")
        require(re.fullmatch("soc[0-9]{2}", actor["block"]) and
                actor["actor"] == actor["block"] + actor["arm"], "actor ID")
        require(actor["family"] in FAMILIES, "family")
        turns = actor["turns"]
        require(type(turns) is list and len(turns) in (5, 6), "turn count")
        days = [check_turn(turn) for turn in turns]
        require(days == sorted(days) and len(set(days)) >= 4 and len(set(days)) < len(days),
                "session count or chronology")
        require(sum(t["focus"] for t in turns) == 2, "focus count")
        sessions += len(set(days))
        spans.append((days[-1] - days[0]).days)
        blocks[actor["block"]].append(actor)
        rows.extend(turns)
    for pair in blocks.values():
        check_pair(pair)
    tasks = Counter(t["task"] for t in rows)
    families = Counter(a["family"] for a in actors for _ in a["turns"])
    probes = Counter(t["probe"] for t in rows)
    sensitive = Counter(t["probe"] for t in rows if t["sensitive"])
    neutral = sum(bool(t.get("neutral_incident")) for t in rows)
    require((len(blocks), len(actors), sessions, len(rows)) == (12, 24, 100, 128), "totals")
    require((min(spans), max(spans)) == (45, 80), "elapsed days")
    require(tasks == TASKS and families == FAMILIES and probes == PROBES, "label counts")
    require(sensitive == dict(context=40, history=18, invariant=4, instruction=14)
            and neutral == 7, "sensitivity counts")
    digest = sha256(data).hexdigest()
    require(digest == SHA256, "wrong SHA-256, use the original frozen file")
    return dict(sha256=digest, blocks=len(blocks), actors=len(actors), sessions=sessions,
                turns=len(rows), elapsed_days_min_max=[min(spans), max(spans)],
                tasks=tasks, families=families, probes=probes, sensitive_probes=sensitive,
                focus=sum(t["focus"] for t in rows), sensitive=sum(sensitive.values()),
                focus_sensitive=sum(t["sensitive"] and t["focus"] for t in rows),
                neutral_incident=neutral)


if __name__ == "__main__":
    print(json.dumps(validate(DATA.read_bytes()), indent=2, sort_keys=True))
