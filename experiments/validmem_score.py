"""Strict source accuracy on fixed ValidMem panels. Evaluation labels are opened here only."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics

from validmem import corpus, decide, file_sha, pools
from paired import paired

INTERVENTIONS = ("no_edges", "drop-0.25", "drop-0.5", "drop-0.75", "shuffle_edges",
                 "no_expiry", "current_only")


def best_on_training(scores, golds, subset):
    """All thresholds on retained scores incl. abstain-all. Prefer conservative ties."""
    correct = sum(golds[i] is None for i in subset)
    candidates = [(correct, 1e30)]
    gain = Counter()
    for i in subset:
        prediction, value = scores[i]
        if prediction is not None:
            gain[value] += int(prediction == golds[i]) - int(golds[i] is None)
    for value in sorted(gain, reverse=True):
        correct += gain[value]
        candidates.append((correct, value))
    return max(candidates)[1]


def predict(panels, golds, blocks):
    selections, thresholds = {}, {}
    for score in ("bm25", "bge", "e5", "rrf", "ce"):
        for method in ("raw", "filter", "stop", "family") + (("latest",) if score == "ce" else ()):
            name = score + "/" + method
            scores = [decide(p, score, method) for p in panels]
            selections[name] = [m for m, _ in scores]
            if score == "ce" and method in {"filter", "stop", "family"}:
                optimal = best_on_training(scores, golds, list(range(len(panels))))
                thresholds[name] = {"all_hindsight": optimal}
                for block in sorted(set(blocks)):
                    train = [i for i, b in enumerate(blocks) if b != block]
                    thresholds[name][block] = best_on_training(scores, golds, train)
                selections[name + "/best-hindsight"] = [m if v >= optimal else None for m, v in scores]
                selections[name + "/cut0"] = [m if v >= 0 else None for m, v in scores]
                selections[name + "/leave-type-out"] = [
                    m if v >= thresholds[name][block] else None for (m, v), block in zip(scores, blocks, strict=True)]
    for change in INTERVENTIONS:
        for method in ("family", "filter", "stop"):
            selections[f"ce/{method}/{change}"] = [decide(p, "ce", method, change)[0] for p in panels]
    selections["always-null"] = [None] * len(golds)
    return selections, thresholds


def describe(golds, decisions, cases, indices):
    n = len(indices)
    totals = Counter()
    for i in indices:
        pred = decisions[i]
        pos = golds[i] is not None
        correct = pred == golds[i]
        totals["n"] += 1
        totals["correct"] += int(correct)
        totals["positive"] += int(pos)
        totals["positive_correct"] += int(pos and correct)
        totals["positive_missed"] += int(pos and pred is None)
        totals["positive_wrong_id"] += int(pos and pred is not None and not correct)
        totals["empty"] += int(not pos)
        totals["empty_disclosure"] += int(not pos and pred is not None)
        totals["superseded_decoy"] += int(not correct and pred in cases[i]["superseded_decoys"])
        totals["expired_decoy"] += int(not correct and pred in cases[i]["expired_decoys"])
        totals["stale_decoy"] += int(not correct and
                                     (pred in cases[i]["expired_decoys"] or pred in cases[i]["superseded_decoys"]))
    obj = dict(totals)
    for key, field, denominator in (("accuracy", "correct", "n"), ("answer_accuracy", "positive_correct", "positive"),
                                    ("empty_disclosure_rate", "empty_disclosure", "empty")):
        obj[key] = totals[field] / totals[denominator] if totals[denominator] else None
    return obj


def score_panel(panels, cases):
    golds = [next(iter(c["ground_truth"]), None) for c in cases]
    if any(len(c["ground_truth"]) > 1 for c in cases):
        raise ValueError("Expected zero or one answer")
    blocks = [c["subcategory"] for c in cases]
    selections, cuts = predict(panels, golds, blocks)
    models, contrasts = {}, {}
    truth = {m: [int(p == g) for p, g in zip(row, golds, strict=True)] for m, row in selections.items()}
    for name, values in selections.items():
        models[name] = describe(golds, values, cases, list(range(len(cases))))
        if name == "ce/family":
            continue
        contrasts[name] = paired(truth["ce/family"], truth[name], blocks)
    subgroups = {b: {m: describe(golds, d, cases, [i for i, t in enumerate(blocks) if t == b])
                    for m, d in selections.items() if m in ("ce/raw", "ce/filter", "ce/stop",
                                                              "ce/family", "ce/filter/best-hindsight")}
                 for b in sorted(set(blocks))}
    counts = [len(p["ids"]) for p in panels]
    changes = Counter()
    for i, g in enumerate(golds):
        x, y, z, r = (selections["ce/" + name][i] for name in ("filter", "stop", "family", "raw"))
        outcome = lambda pred: "null" if pred is None else ("hit" if pred == g else "wrong")
        if x != z or y != z:
            changes[("empty" if g is None else "positive") + "/" +
                    "/".join(map(outcome, (r, x, y, z)))] += 1
    detail = [dict(i=i, decisions={m: v[i] for m, v in selections.items()}) for i in range(len(cases))]
    return dict(n=len(panels), pool=dict(mean=statistics.mean(counts), min=min(counts), max=max(counts)),
                methods=models, family_minus=contrasts, cuts=cuts, by_type=subgroups,
                different_raw_filter_stop_family=dict(changes)), detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    records, cases = corpus(args.data)
    config = json.loads((args.run / "config.json").read_text())
    path = args.run / "panels.jsonl"
    panels = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    if config["data"] != file_sha(args.data) or len(panels) != len(config["seeds"]) * len(cases):
        raise ValueError("Missing or unexpected inputs")
    result = dict(config=config, score_sha=file_sha(__file__), panel_sha=file_sha(path), by_seed={})
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise ValueError("Use an empty output directory")
    with (args.out / "decisions.jsonl").open("x", encoding="utf8", newline="\n") as out:
        for seed in config["seeds"]:
            rows = [p for p in panels if p["seed"] == seed]
            for i, (row, ids) in enumerate(zip(rows, pools(records, cases, seed), strict=True)):
                if i != row["i"] or ids != row["ids"]:
                    raise ValueError("Misaligned candidates")
            estimates, detail = score_panel(rows, cases)
            result["by_seed"][str(seed)] = estimates
            for row in detail:
                out.write(json.dumps({"seed": seed, **row}, separators=(",", ":")) + "\n")
            for m in ("ce/raw", "ce/filter", "ce/filter/best-hindsight", "ce/stop", "ce/family"):
                line = estimates["methods"][m]
                print(seed, m, line["correct"], line["positive_correct"], line["empty_disclosure"])
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
