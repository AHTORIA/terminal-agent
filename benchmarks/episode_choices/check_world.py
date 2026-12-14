"""Post-release structural audit. No retrieval model and no formal evaluation."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date, timedelta
from hashlib import sha256
from itertools import combinations, product
import json
from statistics import mean, median
import re

from . import api, assemble


def need(ok, *reason):
    if not ok:
        raise ValueError(reason)


def own_digest(obs):
    text = json.dumps(obs, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return sha256(text.encode("utf-8")).hexdigest()


def indices(xs, count):
    return (type(xs) is list and all(type(i) is int and 0 <= i < count for i in xs)
            and sorted(set(xs)) == xs)


def inspect(obs, gold):
    need(set(obs) == {"history", "current"}, "extra observation keys")
    h, q = obs["history"], obs["current"]
    n = len(h)
    need(35 <= n <= 120 and set(q) == {"text", "date"}, "bad observation")
    for i, row in enumerate(h):
        need(set(row) == {"text", "index", "date"} and type(row["index"]) is int
             and row["index"] == i, "wrong index")
    dates = []
    texts = []
    for row in [*h, q]:
        stamp, text = row["date"], row["text"]
        dates.append(date.fromisoformat(stamp))
        need(dates[-1].isoformat() == stamp, "date")
        need(text == text.strip() and re.search(r"[\u4e00-\u9fff]", text)
             and not re.search(r"[|¦{}\x00-\x1f]|(?:DN?|C|DC)\d\d\b", text), "authoring trace")
        texts.append(text)
    need(len(set(texts)) == len(texts), "repeated line")
    need(all(a < b for a, b in zip(dates, dates[1:])), "chronology")
    need((dates[-1]-dates[0]).days >= 90, "short time horizon")
    need(set(gold) == {"track", "unit", "pair", "minimal", "forbidden",
                       "boundary", "irrelevant", "why"}, "answer keys")
    need(gold["track"] in {"native", "constructed"} and gold["unit"]
         and type(gold["pair"]) is str and len(gold["why"]) > 6, "metadata")
    cs = gold["minimal"]
    need(cs and all(indices(c, n) and len(c) <= 4 for c in cs), "evidence bounds")
    need(all(not set(x).issubset(y) and not set(y).issubset(x) for x, y in combinations(cs, 2)),
         "redundant option")
    need(all(indices(gold[k], n) for k in ("forbidden", "boundary", "irrelevant")), "index range")
    union = set().union(*map(set, cs))
    forbid, irrelevant = set(gold["forbidden"]), set(gold["irrelevant"])
    need(set(gold["boundary"]) <= forbid and not (union & forbid)
         and irrelevant == set(range(n))-union-forbid, "not a partition")
    return dates, texts


def can_share(a, b):
    """A strict pass on both sides exists iff some admissible union works."""
    if bool(a["minimal"][0]) != bool(b["minimal"][0]):
        return False
    bad = set(a["forbidden"] + b["forbidden"])
    return any(len(set(x+y)) <= 4 and bad.isdisjoint(x+y)
               for x, y in product(a["minimal"], b["minimal"]))


def deadline_check(unit, pair):
    """Recompute the last valid date from the words, independently of event slots."""
    (x, y) = sorted(pair, key=lambda r: r["obs"]["current"]["date"])
    earlier, later = [date.fromisoformat(s["obs"]["current"]["date"]) for s in (x, y)]
    history = x["obs"]["history"]
    if unit == "N05":
        phrase = "十月二十号"
        cutoff = date(2024, 10, 20)
    elif unit in {"DC02", "C03"}:
        match, = re.findall(r"\d{4}-\d\d-\d\d", " ".join(d["text"] for d in history))
        phrase = match
        cutoff = date.fromisoformat(match) + timedelta(days=2 if unit == "C03" else 0)
    else:
        raise ValueError("unexamined date-only question")
    temporary, = [d["index"] for d in history if phrase in d["text"]]
    need(earlier == cutoff and later == cutoff+timedelta(days=1), "deadline off by one")
    need(all(temporary in c for c in x["gold"]["minimal"])
         and temporary in y["gold"]["forbidden"], "wrong deadline key")


def measure(block):
    positions, ages, spans = [], [], []
    lengths, families, pairs, signatures = (defaultdict(list) for _ in range(4))
    shared = defaultdict(set)
    unit_names = set()
    all_text = set()
    totals = Counter()
    for r in block:
        g, o = r["gold"], r["obs"]
        dates, lines = inspect(o, g)
        unit = g["unit"]
        unit_names.add(unit)
        spans.append((dates[-1]-dates[0]).days)
        all_text.update(lines)
        for t in lines[:-1]:
            shared[t].add(unit)
        totals["multiple_minimal"] += int(len(g["minimal"]) > 1)
        totals["with_boundary"] += int(bool(g["boundary"]))
        totals[f"min_size_{min(map(len, g['minimal']))}"] += 1
        if g["pair"]:
            pairs[unit, g["pair"]].append(r)
        if g["track"] == "native":
            families[unit].append(o["history"])
        else:
            signatures[unit].append(len(o["history"]))
        for i in {i for c in g["minimal"] for i in c}:
            positions.append(i*4//len(o["history"]))
            ages.append((dates[-1]-dates[i]).days)
            lengths["evidence"].append(len(lines[i]))
        for kind in ("forbidden", "irrelevant"):
            lengths[kind].extend(len(lines[i]) for i in g[kind])
    for key, group in sorted(pairs.items()):
        need(len(group) == 2, "pair size", key)
        x, y = group
        need(not can_share(x["gold"], y["gold"]), "trivial joint answer", key)
        same = x["obs"]["current"]["text"] == y["obs"]["current"]["text"]
        totals["same_request"] += int(same)
        identical = x["obs"]["history"] == y["obs"]["history"]
        totals["same_history"] += int(identical)
        totals["date_only"] += int(same and identical)
        if same and identical:
            deadline_check(key[0], group)
    for unit, histories in families.items():
        full = max(histories, key=len)
        need(all(h == full[:len(h)] for h in histories), "person diverges", unit)
    repeat = sum(len(v) > 1 for v in shared.values())
    if families:
        need(not repeat, "shared native line")
    if signatures and not any(s.startswith("D") for s in signatures):
        for unit, sizes in signatures.items():
            bands = set(0 if n <= 55 else (1 if n <= 86 else 2) for n in sizes)
            need(len(set(sizes)) == 3 and bands == {0, 1, 2}, "length strata", unit)
    stats = dict(rows=len(block), units=len(unit_names), pairs=len(pairs), shared_lines=repeat,
                 unique_history_lines=len(shared), distinct_queries=len({r["obs"]["current"]["text"]
                                                                       for r in block}),
                 history_span_days=[min(spans), median(spans), max(spans)],
                 evidence_age_days=[min(ages), median(ages), max(ages)],
                 evidence_quartiles=[positions.count(i) for i in range(4)],
                 evidence_at_least_90_days=sum(x >= 90 for x in ages),
                 mean_chars={k: round(mean(v), 2) for k, v in lengths.items()}, **totals)
    return stats, all_text


def audit(dev, test):
    all_seen, used_units = set(), set()
    output = {}
    for label, rows in (("dev", dev), ("test", test)):
        need(len(rows) == len({own_digest(r["obs"]) for r in rows}), "duplicate observation")
        output[label] = {}
        for track in ("native", "constructed"):
            block = [r for r in rows if r["gold"]["track"] == track]
            stats, texts = measure(block)
            units = {r["gold"]["unit"] for r in block}
            need(not used_units & units, "cross-split unit")
            need(not texts & all_seen, "cross-split line")
            used_units.update(units)
            all_seen.update(texts)
            output[label][track] = stats
    return output


def check_extension():
    """Extra unscored layout, never materialized as part of the study."""
    original = list(assemble.constructed.worlds("test"))
    more = list(assemble.constructed.worlds("test", more=1))
    need(len(more) > len(original), "no expansion")
    ids = {own_digest(assemble.compile_row("constructed", *r)["obs"]) for r in original}
    augmented = set()
    for item in more:
        sample = assemble.compile_row("constructed", *item)
        inspect(sample["obs"], sample["gold"])
        augmented.add(own_digest(sample["obs"]))
    need(ids < augmented and len(augmented) == len(more), "changed or duplicate extension")
    return len(augmented)-len(ids)


def main():
    material = assemble.check_files()
    dev, inputs, answers = api.dev(), api._read("blind.json"), api._read("answers.json")
    need(len(inputs) == len(answers), "answer count")
    keys = [own_digest(s) for s in inputs]
    need(keys == sorted(answers), "answer mapping or order")
    test = [dict(obs=obs, gold=answers[k]) for obs, k in zip(inputs, keys, strict=True)]
    stats = audit(dev, test)
    print(json.dumps(dict(hashes=material, stats=stats, extension=check_extension()),
                     sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
