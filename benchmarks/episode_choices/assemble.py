"""Offline authoring tools. Hidden until the protocol permits full disclosure.

No program uses a model or external data. Run as a module. By default this
compares in-memory reconstruction with disk, without changing any file.
"""
from __future__ import annotations

from datetime import date
from hashlib import sha256
import json

from . import api, constructed, native


def dates(lines, start_year):
    """Native diaries use compact calendar dates and optional private anchors."""
    year, previous = start_year, None
    records = []
    for line in lines.strip().splitlines():
        mmdd, text = line.split(" ", 1)
        if previous and previous > mmdd:
            if previous[:2] < "10" or mmdd[:2] > "03":
                raise ValueError(("out of order", line))
            year += 1
        day = date(year, int(mmdd[:2]), int(mmdd[2:]))
        previous = mmdd
        records.append((day.isoformat(), text))
    return records


def compile_row(track, unit, history, query):
    day, text, alternatives, exclude, why, pair = query
    date.fromisoformat(day)
    labels = {}
    public = []
    for stamp, phrase in history:
        if stamp == day:
            raise ValueError(("ambiguous same-day cut", unit, stamp))
        if stamp > day:
            break
        idx = len(public)
        if "|" in phrase:
            tag, phrase = phrase.split("|")
            if tag in labels or not tag.isascii() or not tag.isalnum():
                raise ValueError(("bad anchor", unit, tag))
            labels[tag] = idx
        public.append(dict(index=idx, date=stamp, text=phrase))
    try:
        minimal = [sorted(labels[t] for t in cell.split()) for cell in alternatives.split("/")]
        forbidden = sorted(labels[t.removeprefix("!")] for t in exclude.split())
        boundary = sorted(labels[t[1:]] for t in exclude.split() if t.startswith("!"))
    except KeyError as exc:
        raise ValueError(("missing or future anchor", unit, day, exc)) from exc
    relevant = {i for alt in minimal for i in alt}
    irrelevant = sorted(set(range(len(public))) - relevant - set(forbidden))
    gold = dict(track=track, unit=unit, pair=pair, minimal=minimal, forbidden=forbidden,
                boundary=boundary, irrelevant=irrelevant, why=why)
    obs = dict(history=public, current=dict(date=day, text=text))
    return dict(obs=obs, gold=gold)


def build(split):
    rows = []
    for unit, year, lines, questions in (native.DEV if split == "dev" else native.TEST):
        history = dates(lines, year)
        for query in questions:
            rows.append(compile_row("native", unit, history, query))
    for unit, history, query in constructed.worlds(split):
        rows.append(compile_row("constructed", unit, history, query))
    if split == "test":
        # Order depends only on visible text and the public observation format.
        rows.sort(key=lambda r: api.digest(r["obs"]))
    return rows


def dimensions(rows):
    result = {}
    for track in ("native", "constructed"):
        block = [s for s in rows if s["gold"]["track"] == track]
        if not block:
            continue
        sizes = [len(s["obs"]["history"]) for s in block]
        result[track] = dict(n=len(block), units=len({s["gold"]["unit"] for s in block}),
                             pairs=sum(bool(s["gold"]["pair"]) for s in block)//2,
                             min_history=min(sizes), max_history=max(sizes))
    return result


def artifacts():
    dev, test = build("dev"), build("test")
    return {"dev.json": dev, "blind.json": [r["obs"] for r in test],
            "answers.json": {api.digest(r["obs"]): r["gold"] for r in test},
            "map.json": dict(dev=dimensions(dev), test=dimensions(test))}


def render(name, data):
    if name == "dev.json":
        return (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    if name == "blind.json":
        return b"[\n" + b",\n".join(map(api.encode, data)) + b"\n]\n"
    if name == "answers.json":
        lines = [api.encode(k) + b":" + api.encode(data[k]) for k in sorted(data)]
        return b"{\n" + b",\n".join(lines) + b"\n}\n"
    return api.encode(data) + b"\n"


def check_files():
    result = {}
    for name, data in artifacts().items():
        raw = render(name, data)
        if (api.HERE / name).read_bytes().replace(b"\r\n", b"\n") != raw:
            raise ValueError(f"Materialized {name} differs")
        result[name] = sha256(raw).hexdigest()
    return result


if __name__ == "__main__":
    print(json.dumps(check_files(), sort_keys=True))
