"""Prepare answer-free R11 action forecasts and the separate local-reader sample."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import time
import psutil

from source import DYNAMICS, HERE, LETTERS, corpus, encode, gate, history, load, parser, reader, require, save, sha
from projection import public_options, sample_keys
from actions import READER, clear, decide, history_slice

CONTRACT = "0bb234a57932d89e8d38e9c9e2a9989146e77658f627af51f3957eaf54455205"
PILOT = "5c72d85b122fd6109e4ad4866c3bb82bcfb1b9b06ed92279ea162575bbcb50c2"


def versions():
    files = [HERE / x for x in ("actions.py", "plan.py", "source.py", "projection.py", "PROTOCOL.md")]
    files.extend(DYNAMICS / x for x in ("upstream.py", "protocol.json"))
    hashes = {p.name: sha(p.read_text(encoding="utf8")) for p in files}
    require(hashes["PROTOCOL.md"] == CONTRACT, "Changed protocol")
    return hashes


def describe(work, rows, split):
    return {"split": split, "files": versions(), "projection": sha(encode(rows)),
            "sample": sha(encode(sorted(sample_keys(rows))))}


def one(row, raw, api, prompt):
    segments = api["parse_conversations"](raw)
    units, query, current, timeline = history_slice(segments)
    options = row["options"]
    if not units or not query:
        return dict(status="no_history", choices={}, timeline=timeline, stats={}, reader={})
    choice, panels, stats = decide(units, query, options)
    contexts = {}
    if prompt:
        question = api["build_question"]({"options": public_options(options)})
        for name in READER:
            indices = panels.get(name, [])
            material = "\n\n".join(units[i].render() for i in indices)
            contexts[name] = "Earlier interactions:\n" + material + "\n\nCurrent interaction:\n" + current + "\n\n" + question
    return dict(status="ok", choices={k: LETTERS[v] for k, v in choice.items()}, stats=stats,
                timeline=timeline, reader=contexts)


def collect(work, rows, split, pilot=False):
    folder = work / split
    info = describe(work, rows, split)
    require(info == load(folder / "policy.json"), "Policy input or source changed")
    include = sample_keys(rows) if pilot else None
    result = {}
    code = sha(encode(info))
    for row in rows:
        if include is not None and row["key"] not in include:
            continue
        record = load(folder / "forecasts" / (row["key"]+".json"))
        require(record["key"] == row["key"] and record["policy"] == code, "Changed row or policy")
        result[row["key"]] = record
    end = folder / ("trial.json" if pilot else "all.json")
    require(load(end)["forecasts"] == sha(encode(result)), "Damaged predictions")
    return result


def build(data, work, split="dev", unlock=False, pilot=False):
    gate(split, unlock)
    start = time.perf_counter()
    rows = corpus(work, split, unlock)
    folder = work / split
    pool = sample_keys(rows)
    require(len(pool) == len(set(x["actor"] for x in rows)), "Incomplete trial")
    config = describe(work, rows, split)
    require(split != "dev" or config["sample"] == PILOT, "Trial changed")
    save(folder/"policy.json", config)
    fingerprint = sha(encode(config))
    api = reader(data, "horizon/evaluate.py")
    by_person = defaultdict(list)
    for row in rows:
        if not pilot or row["key"] in pool:
            by_person[row["actor"]].append(row)
    complete = {}
    for j, actor in enumerate(sorted(by_person)):
        clear()
        for row in by_person[actor]:
            key = row["key"]
            target = folder / "forecasts" / (key+".json")
            if not target.exists():
                policy = one(row, history(work, split, row), api, key in pool)
                save(target, dict(key=key, policy=fingerprint, **policy))
            record = load(target)
            require(record["policy"] == fingerprint and record["key"] == key, "Different cached policy")
            complete[key] = record
        if (j+1) % 10 == 0:
            print("users", j+1, "items", len(complete), "elapsed", round(time.perf_counter()-start, 1), flush=True)
    if pool.issubset(complete):
        sub = {k: r for k, r in complete.items() if k in pool}
        save(folder / "trial.json", dict(forecasts=sha(encode(sub)), n=len(sub), policy=fingerprint))
    if not pilot:
        require(len(rows) == len(complete), "Missing output")
        save(folder / "all.json", dict(forecasts=sha(encode(complete)), n=len(complete), policy=fingerprint))
    print("complete", len(complete), "elapsed", round(time.perf_counter()-start, 3),
          "peak bytes", getattr(psutil.Process().memory_info(), "peak_wset", None),
          "status", len([r for r in complete.values() if r["status"] != "ok"]), flush=True)


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--pilot-only", action="store_true")
    args = cli.parse_args()
    build(args.data, args.work, args.split, args.release_holdout, args.pilot_only)
