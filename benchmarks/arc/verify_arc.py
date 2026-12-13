"""Offline integrity checks for ARC v1. No models, training or example output."""

from __future__ import annotations

import hashlib
import itertools
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASETS = {"holdout": "h", "ood": "o"}
KINDS = frozenset(
    ("recall", "update", "temporal", "emotion", "unknown", "multihop", "goal", "correction")
)
KEY = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*")
MIXED = re.compile("[a-zA-Z0-9]")


def check(condition: bool, where: str, detail: str) -> None:
    if not condition:
        raise ValueError(f"{where}: {detail}")


def unique_fields(items: list[tuple[str, object]]) -> dict:
    obj = dict(items)
    check(len(items) == len(obj), "JSON", "duplicate object member")
    return obj


def nonempty(text: object) -> bool:
    return (
        type(text) is str
        and bool(text)
        and text == text.strip()
        and all(unicodedata.category(c) not in {"Cf", "Cc", "Cs"} for c in text)
    )


def normalize(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def rows_from_bytes(raw: bytes, split: str) -> list[dict]:
    check(raw.endswith(b"\n") and b"\r" not in raw, split, "expected LF with final newline")
    check(not raw.startswith(b"\xef\xbb\xbf"), split, "UTF-8 BOM")
    lines = raw.decode("utf-8")[:-1].split("\n")
    rows = []
    for i, line in enumerate(lines, 1):
        try:
            rows.append(json.loads(line, object_pairs_hook=unique_fields))
        except ValueError:
            raise ValueError(f"{split} row {i}: malformed JSON or duplicate key") from None
    return rows


def validate_actor(actor: dict, prefix: str, seen_actors: set, seen_text: set) -> None:
    check(type(actor) is dict and set(actor) == {"actor", "events", "queries"},
          prefix, "actor schema")
    owner = actor["actor"]
    check(type(owner) is str and re.fullmatch(r"arc_" + prefix + r"[0-9]{2}", owner),
          prefix, "actor namespace")
    check(owner not in seen_actors, owner, "actor collision")
    seen_actors.add(owner)
    events, queries = actor["events"], actor["queries"]
    check(type(events) is list and 5 <= len(events) <= 12, owner, "event count")
    check(type(queries) is list and 4 <= len(queries) <= 8, owner, "query count")
    event_days: dict[str, int] = {}
    all_days: set[int] = set()
    keys: set[str] = set()
    for role, records in (("e", events), ("q", queries)):
        previous = -1
        for i, rec in enumerate(records, 1):
            ident = f"{role}{i:02d}"
            here = owner + "/" + ident
            extras = {"key", "quote"} if role == "e" else {"terms", "kind", "gold", "forbidden"}
            check(type(rec) is dict and set(rec) == {"id", "day", "text"} | extras,
                  here, "record schema")
            check(rec["id"] == ident, here, "local id order")
            day = rec["day"]
            check(type(day) is int and day > previous and day not in all_days,
                  here, "chronology, negative day, day type or same-day collision")
            all_days.add(day)
            previous = day
            text = rec["text"]
            check(nonempty(text), here, "blank, padded or control text")
            normalized = normalize(text)
            check(normalized and normalized not in seen_text, here, "duplicate normalized text")
            seen_text.add(normalized)
            if role == "e":
                key = rec["key"]
                check(nonempty(key) and len(key) <= 96 and KEY.fullmatch(key),
                      here, "invalid ASCII snake_case key")
                check(rec["quote"] == text, here, "v1 requires complete verbatim quote")
                event_days[ident] = day
                keys.add(key)
                continue
            check(day > events[0]["day"], here, "empty history")
            terms = rec["terms"]
            check(type(terms) is list and 1 <= len(terms) <= 5, here, "term count")
            for t in terms:
                check(nonempty(t) and len(t) <= 16 and t in text and t not in keys,
                      here, "term not in query, field name or length")
            check(len(set(terms)) == len(terms), here, "duplicate term")
            check(nonempty(rec["kind"]) and rec["kind"] in KINDS, here, "unknown kind")
            gold, bad = rec["gold"], rec["forbidden"]
            check(type(gold) is list and type(bad) is list, here, "evidence list type")
            refs = gold + bad
            for ref in refs:
                check(type(ref) is str and ref in event_days and event_days[ref] < day,
                      here, "invalid or future evidence reference")
            check(len(set(refs)) == len(refs), here, "duplicate or overlapping evidence")
            check((not gold) == (rec["kind"] == "unknown"), here, "answerability")
            check(gold or bad, here, "unknown without distractor")
            check(rec["kind"] != "multihop" or len(gold) >= 2, here, "missing evidence")
    check(queries[0]["day"] < events[-1]["day"] < queries[-1]["day"],
          owner, "interleaving or terminal query")
    check(max(all_days) - min(all_days) >= 90, owner, "less than 90 simulated days")


def split_summary(rows: list[dict]) -> dict:
    events = [e for actor in rows for e in actor["events"]]
    queries = [q for actor in rows for q in actor["queries"]]
    spans = [a["queries"][-1]["day"] - a["events"][0]["day"] for a in rows]
    lags = []
    interleaved = 0
    for actor in rows:
        days = {e["id"]: e["day"] for e in actor["events"]}
        for q in actor["queries"]:
            interleaved += int(q["day"] < actor["events"][-1]["day"])
            if q["gold"]:
                lags.append(q["day"] - min(days[i] for i in q["gold"]))
    by_kind = Counter(q["kind"] for q in queries)
    check(set(by_kind) == KINDS, "split", "missing kind")
    return {
        "actors": len(rows),
        "events": len(events),
        "queries": len(queries),
        "kinds": dict(by_kind),
        "answerable": len(lags),
        "gold_cardinality": dict(Counter(str(len(q["gold"])) for q in queries)),
        "answerable_with_forbidden": sum(bool(q["gold"] and q["forbidden"]) for q in queries),
        "multi_source": sum(len(q["gold"]) >= 2 for q in queries),
        "before_last_event": interleaved,
        "simulated_span_days_min_max": [min(spans), max(spans)],
        "answerable_oldest_required_ge90d": sum(lag >= 90 for lag in lags),
        "oldest_required_max_days": max(lags),
        "events_with_ascii_letter_or_digit": sum(bool(MIXED.search(e["text"])) for e in events),
        "queries_with_ascii_letter_or_digit": sum(bool(MIXED.search(q["text"])) for q in queries),
    }


def top_overlap(rows: list[dict], role: str) -> float:
    grams = []
    for owner in rows:
        for rec in owner[role]:
            t = normalize(rec["text"])
            grams.append((owner["actor"], {t[i:i+3] for i in range(len(t)-2)}))
    best = 0.0
    for (a, x), (b, y) in itertools.combinations(grams, 2):
        if a != b:
            shared = len(x & y)
            best = max(best, shared / max(1, len(x) + len(y) - shared))
    return round(best, 6)


def inspect_files(directory: Path) -> dict:
    seen_actors, seen_text = set(), set()
    splits, all_rows = {}, []
    for split, prefix in DATASETS.items():
        raw = (directory / f"{split}.jsonl").read_bytes()
        rows = rows_from_bytes(raw, split)
        check(len(rows) == 32, split, "incomplete v1 split")
        for actor in rows:
            validate_actor(actor, prefix, seen_actors, seen_text)
        splits[split] = {"sha256": hashlib.sha256(raw).hexdigest(), **split_summary(rows)}
        all_rows.extend(rows)
    return {
        "release": "arc-v1",
        "epoch": "2025-01-01",
        "splits": splits,
        "max_distinct_actor_trigram_jaccard": {
            role: top_overlap(all_rows, role) for role in ("events", "queries")
        },
    }


def verify(directory: Path = ROOT) -> dict:
    reference = json.loads((directory / "manifest.json").read_text(encoding="utf-8"),
                           object_pairs_hook=unique_fields)
    actual = inspect_files(directory)
    check(reference == actual, "manifest", "fingerprint or aggregate mismatch")
    return actual


if __name__ == "__main__":
    try:
        result = verify()
    except (OSError, ValueError) as error:
        sys.exit(f"ARC verification failed: {error}")
    for name, info in result["splits"].items():
        print(f"{name} OK  actors={info['actors']} events={info['events']} "
              f"queries={info['queries']} sha256={info['sha256']}")
