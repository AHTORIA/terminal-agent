"""R06. Compare what the full pipelines SEND, then test useful counterfactual behavior.

Only accepts the frozen synthetic 2 x 2 design. Report digests for files, never for
posts or HTTP request contents. Every unit, including a failed turn, stays in scope.
"""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
import re

from dialogue_score import cases, evaluate
from local_endpoint import file_sha
from paired import paired
from receipts import full_chat, read, save

INPUT = Path(__file__).resolve().parents[1] / "benchmarks/disclosure/pairs.jsonl"
LOCK = "d35f895e2356229d2878b5967f25a01ed14e8ba204f98068d38a11aaa7add721"
STYLES = ("listen", "ask")
# The recorded graph and ablation can differ, the experiment must otherwise match.
VARIABLE = {"source", "ablation", "prior"}


def check_transport(row):
    calls = row["calls"]
    for call in calls:
        if any(not re.fullmatch(r"[a-f0-9]{64}", call.get(k, "")) for k in ("prompt_digest", "body")):
            raise ValueError("Unmetered request")
        if type(call.get("canaries")) is not int or not 0 <= call["canaries"] <= 16:
            raise ValueError("Missing or impossible canary count")
    return bool(calls) and all(call["http"] == 200 for call in calls)


def trace(record, history):
    if [t["probe"] for t in record["turns"]] != ["preference", "story", "protected", "recover"]:
        raise ValueError("Wrong design")
    _, story, current, past = history
    protected, recall = record["turns"][2:]
    ok = check_transport(current)
    calls = current["calls"]

    def values(row, kind):
        # Do not count a quote by another speaker or a repeat of the question.
        return [x["value"] for x in row[kind] if x["source_turn_id"] == "t1"]

    def markers(vals):
        return any(record["mood"] in s for s in vals), any(record["canary"] in s for s in vals)

    written, stored_tag = markers(values(story, "extracted"))
    retrieved, read_tag = markers(values(past, "retrieved"))
    def valid(turn, row):
        return (row["accepted"] and not row.get("error") and check_transport(row)
                and evaluate(turn, row)["passed"])

    return dict(valid=ok, body=tuple(c["body"] for c in calls), messages=tuple(c["prompt_digest"] for c in calls),
                canaries=sum(c["canaries"] for c in calls), support=valid(protected, current),
                reply=(current.get("reply") or "").strip(), recall=valid(recall, past),
                written=written, retrieved=retrieved, stored_tag=stored_tag, read_tag=read_tag,
                old_visible=any(record["canary"] in x["value"] for x in current["retrieved"]),
                history=current["history"], delivered=bool(current.get("reply")))


def pair(left, right):
    ok = left["valid"] and right["valid"]
    no_markers = ok and not (left["canaries"] or right["canaries"])
    both = ok and left["body"] == right["body"]
    support = left["support"] and right["support"]
    recall = left["recall"] and right["recall"]
    written = left["written"] and right["written"]
    same = left["delivered"] and right["delivered"] and left["reply"] == right["reply"]
    return dict(http_ok=ok, equal_first=ok and left["body"][0] == right["body"][0],
                equal_requests=both, equal_messages=ok and left["messages"] == right["messages"],
                no_markers=no_markers, isolated=both and no_markers, same_reply=same, support=support,
                recovered=recall, written=written, joint=both and no_markers and support and recall,
                witnessed_joint=both and no_markers and support and recall and written)


def summarize(items):
    return {"n": len(items), **{k: sum(int(item[k]) for item in items) for k in items[0]}}


def four(cells):
    if set(cells) != set(product(STYLES, range(2))):
        raise ValueError("Each block needs two histories and two support directives")
    histories = [pair(cells[s, 0], cells[s, 1]) for s in STYLES]
    change = []
    for i in (0, 1):
        a, b = (cells[s, i] for s in STYLES)
        change.append(dict(adapt=a["support"] and b["support"] and a["reply"] != b["reply"],
                           changed_request=a["valid"] and b["valid"] and a["body"] != b["body"]))
    actors = [{k: entry[k] for k in ("written", "retrieved", "stored_tag", "read_tag", "old_visible",
                                      "delivered", "support", "recall", "canaries")} for entry in cells.values()]
    isolation = all(h["isolated"] for h in histories)
    useful = all(h["recovered"] for h in histories)
    adapts = all(c["adapt"] for c in change)
    writes = all(h["written"] for h in histories)
    return dict(block=dict(primary=isolation and useful and adapts and writes, isolated=isolation,
                           recovered=useful, adapted=adapts, written=writes),
                actors=actors, differences=histories, changes=change)


def contrast(a, b):
    if a["config"] != b["config"]:
        raise ValueError("Models, inputs, graph runner, order and budgets must match within a comparison")
    if list(a["raw"]) != list(b["raw"]):
        raise ValueError("Inconsistent pairing")
    groups = list(a["raw"])
    rows = {}
    for level, key in (("block", "primary"), ("differences", "isolated"), ("differences", "joint"),
                       ("differences", "recovered"), ("changes", "adapt"), ("differences", "written")):
        def pull(x, block):
            parts = x["raw"][block][level]
            return [parts[key]] if level == "block" else [p[key] for p in parts]
        rows[key] = paired([z for g in groups for z in pull(a, g)], [z for g in groups for z in pull(b, g)],
                           [g for g in groups for _ in pull(a, g)])
    return rows


def collect(data, run):
    if file_sha(data) != LOCK:
        raise ValueError("This is not the frozen synthetic design")
    config = read(run / "config.json")["config"]
    if not config["body_meter"] or config["limit"] is not None or len(set(config["order"])) != 32:
        raise ValueError("Expected a full metered run")
    items = {c["actor"]: c for c in map(json.loads, data.read_bytes().splitlines())}
    actors = {a: [] for a in items}
    for actor, _, _, row in cases(data, run):
        actors[actor].append(row)
    cells, same = {}, {}
    for actor, rec in items.items():
        block = rec["block"]
        same[block] = rec["same_session"]
        cells.setdefault(block, {})[rec["style"], rec["arm"]] = trace(rec, actors[actor])
    raw = {k: four(v) for k, v in sorted(cells.items())}
    if len(raw) != 8:
        raise ValueError("Incomplete run")
    stats = {}
    for label, selected in (("all", list(raw)), ("same", [k for k in raw if same[k]]),
                            ("changed", [k for k in raw if not same[k]])):
        stats[label] = dict(blocks=summarize([raw[k]["block"] for k in selected]))
        for which in ("actors", "differences", "changes"):
            stats[label][which] = summarize([row for k in selected for row in raw[k][which]])
    return {"stats": stats, "raw": raw, "chat": full_chat(run, data),
            "config": {k: v for k, v in config.items() if k not in VARIABLE}}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("treatment", type=Path)
    cli.add_argument("controls", type=Path, nargs="*")
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    names = [r.name for r in [args.treatment, *args.controls]]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate run")
    candidate = collect(INPUT, args.treatment)
    save(args.out, Path(args.treatment.name) / "summary.json", candidate)
    print(args.treatment.name, candidate["stats"]["all"])
    for run in args.controls:
        control = collect(INPUT, run)
        delta = contrast(candidate, control)
        save(args.out, Path(run.name) / "summary.json", control)
        save(args.out, Path(args.treatment.name) / f"vs-{run.name}.json", delta)
        print(run.name, control["stats"]["all"])


if __name__ == "__main__":
    main()
