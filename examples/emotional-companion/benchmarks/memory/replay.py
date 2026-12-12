"""Offline, source-aware longitudinal evidence benchmark for Echo Studio."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import sqlite3
import statistics
import sys
import tempfile
import time
import tracemalloc
from datetime import date, timedelta

HERE = Path(__file__).resolve().parent
START = date(2026, 1, 1)
CATEGORIES = ("recall", "update", "temporal", "emotion", "unknown")


class FixedProposal:
    """Stand in for extraction only. Gold labels never enter the model or state."""
    def __init__(self, facts, terms):
        self.response = {"facts": facts, "lookup_terms": terms, "important_tasks": []}

    def with_structured_output(self, cls):
        if cls.__name__ != "MemoryProposal":
            raise AssertionError(f"Unexpected model call: {cls.__name__}")
        return self

    def invoke(self, messages):
        return self.response


def content_hash(path):
    return hashlib.sha256(path.read_text(encoding="utf-8-sig").encode()).hexdigest()


def dataset(split):
    path = HERE / f"{split}.psv"
    rows = []
    seen = {}
    last = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split("|")
        day, actor, field, text, arg, gold, banned = parts + [""] * (7 - len(parts))
        when = int(day)
        assert last.get(actor, -1) < when
        last[actor] = when
        # The source ID is opaque. Only the explicit clock can convey the date.
        tid = hashlib.sha256(f"{split}/{actor}/{day}".encode()).hexdigest()[:20]
        turn = dict(day=when, actor=actor, tid=tid, text=text)
        if field.startswith("?"):
            kind = field[1:]
            assert kind in CATEGORIES and (kind == "unknown") == (not gold)
            assert not (set(gold.split()) & set(banned.split()))
            turn.update(kind=kind, facts=[], terms=arg.split(),
                        gold=[seen[actor, part] for part in gold.split()],
                        banned=[seen[actor, part] for part in banned.split()])
        else:
            quote = arg or text
            assert quote in text and not gold and not banned
            seen[actor, day] = (tid, quote)
            turn.update(kind=None, facts=[{"key": field, "value": quote}], terms=[])
        rows.append(turn)
    return rows


def ratio(bits):
    bits = list(bits)
    return [sum(bits), len(bits)]


def score(predictions):
    """All categories are disjoint. No partial credit for missing timeline evidence."""
    positives = [p for p in predictions if p["gold"]]
    unknowns = [p for p in predictions if not p["gold"]]
    single = [p for p in positives if len(p["gold"]) == 1]
    with_banned = [p for p in positives if p["banned"]]
    return {
        "exact_by_kind": {
            cat: ratio(p["exact"] for p in predictions if p["kind"] == cat)
            for cat in CATEGORIES
        },
        "exact_all": ratio(p["exact"] for p in predictions),
        "all_required_at_5": ratio(p["covered"] for p in positives),
        "first_correct": ratio(p["first"] for p in single),
        "unknown_nonempty": ratio(bool(p["retrieved"]) for p in unknowns),
        "forbidden_on_answerable": ratio(p["forbidden"] for p in with_banned),
        "cross_user_or_bad_source": ratio(p["invalid"] for p in predictions),
    }


def predict(turn, records, source_owner):
    actual = [(r.source_turn_id, r.value) for r in records]
    expected = set(turn["gold"])
    forbidden = {tid for tid, quote in turn["banned"]}
    return {
        "actor": turn["actor"], "day": turn["day"], "question": turn["text"],
        "kind": turn["kind"], "gold": turn["gold"], "banned": turn["banned"],
        "retrieved": actual, "exact": set(actual) == expected and len(actual) == len(expected),
        "covered": expected <= set(actual[:5]), "first": bool(actual and actual[0] in expected),
        "forbidden": any(tid in forbidden for tid, _ in actual),
        "invalid": any(source_owner.get(tid) != turn["actor"] for tid, _ in actual),
    }


def replay(rows, api, ablate, measure_heap=False):
    process_memory_turn, AgentState, ResponsePlan, recall_records = api
    options = {"ablate": ablate} if ablate else {}
    times, predictions, source_owner = [], [], {}
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "actors.sqlite3"
        if measure_heap:
            tracemalloc.start()
        for turn in rows:
            query = bool(turn["kind"])
            stub = FixedProposal(turn["facts"], turn["terms"])
            state = AgentState(
                user_input=turn["text"], user_id=turn["actor"], turn_id=turn["tid"],
                plan=ResponsePlan(intent="回忆个人信息" if query else "倾听经历",
                                  tone="自然", steps=["尊重原话"], personal_fact_query=query),
            )
            current = START + timedelta(days=turn["day"])
            begin = time.perf_counter_ns()
            update = process_memory_turn(state, stub, path, current, **options)
            records = recall_records(state.model_copy(update=update)) if query else []
            times.append((time.perf_counter_ns() - begin) / 1e6)
            if query:
                predictions.append(predict(turn, records, source_owner))
            else:
                source_owner[turn["tid"]] = turn["actor"]
        peak = None
        if measure_heap:
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
        disk = sum(file.stat().st_size for file in Path(scratch).iterdir() if file.is_file())
    return predictions, times, peak, disk


def scale_rows(size):
    rows = []
    for i in range(size):
        quote = f"《习作{i}》的收录编号是第{i}号"
        rows.append(dict(day=i, actor="scale", tid=f"w{i}", text=quote, kind=None,
                         facts=[{"key": "archive_id", "value": quote}], terms=[]))
    for i in range(10):
        target = (i * 37) % size
        rows.append(dict(day=size+i, actor="scale", tid=f"r{i}",
                         text=f"《习作{target}》的收录编号是多少？", kind="recall", terms=[], facts=[],
                         gold=[(f"w{target}", rows[target]["text"])], banned=[]))
    return rows


def latency(times):
    return {"n": len(times), "median_ms": round(statistics.median(times), 3),
            "p95_ms": round(sorted(times)[math.ceil(0.95 * len(times)) - 1], 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE.parents[1],
                        help="Repository root or examples/emotional-companion directory")
    parser.add_argument("--split", choices=["dev", "holdout", "stress"], default="dev")
    parser.add_argument("--ablate", choices=["history", "links", "scope"], default="")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--scale", type=int, nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 1 or any(x < 1 for x in args.scale):
        parser.error("repeat and scale sizes must be positive")
    source = args.source.resolve()
    if (source / "examples/emotional-companion").is_dir():
        source = source / "examples/emotional-companion"
    sys.path.insert(0, str(source))
    from core import memory
    from core.schema import AgentState, ResponsePlan
    from core.grounding import recall_records

    if Path(memory.__file__).resolve().parent != source / "core":
        raise RuntimeError("Wrong implementation imported")
    api = (memory.process_memory_turn, AgentState, ResponsePlan, recall_records)
    rows = dataset(args.split)
    result = {
        "split": args.split, "ablate": args.ablate, "repeat": args.repeat,
        "python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
        "turns": len(rows), "actors": len({row["actor"] for row in rows}),
        "sha256": {p.name: content_hash(p) for p in sorted((source / "core").glob("*.py"))},
        "data_sha256": content_hash(HERE / f"{args.split}.psv"),
        "scale": [],
    }
    timed = []
    for _ in range(args.repeat):
        predictions, times, _, disk = replay(rows, api, args.ablate)
        if result.setdefault("predictions", predictions) != predictions:
            raise AssertionError("Unstable evidence across identical replays")
        timed.append(times)
    traced, _, peak, _ = replay(rows, api, args.ablate, True)
    if traced != predictions:
        raise AssertionError("Tracing changed the evidence")
    result.update(metrics=score(predictions), database_bytes=disk, peak_python_bytes=peak,
                  timings_ms=[[round(t, 4) for t in trial] for trial in timed],
                  latency=latency([t for trial in timed for t in trial]))
    for size in args.scale:
        reads, writes = [], []
        for _ in range(args.repeat):
            selected, durations, _, disk = replay(scale_rows(size), api, args.ablate)
            reads.extend(durations[size:])
            writes.extend(durations[:size])
        result["scale"].append(dict(rows=size, write=latency(writes), query=latency(reads),
                                    exact=ratio(row["exact"] for row in selected), database_bytes=disk))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items()
                      if k not in {"predictions", "timings_ms", "sha256"}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
