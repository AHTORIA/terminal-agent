"""Regenerate retrieval-only summaries from source offsets, never using model completions."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (BLOCKS, CONTRACT_SHA, EVAL, canonical, guards, limit_environment,
                    read, require, sha, target_groups)

PRIMARY = ("amem.keywords", "dense.keywords")
CONTRASTS = (
    PRIMARY, ("amem.keywords", "dense.raw"), ("amem.keywords", "bm25.keywords"),
    ("amem.keywords", "rrf.keywords"), ("amem.keywords", "amem.raw"),
    ("amem.raw", "dense.raw"), ("amem.raw", "bm25.raw"), ("amem.raw", "rrf.raw"),
    ("amem.keywords", "anchors.keywords"), ("anchors.keywords", "analysis.keywords"),
    ("amem.raw", "anchors.raw"), ("anchors.raw", "analysis.raw"),
    ("analysis.raw", "dense.raw"), ("analysis.keywords", "dense.keywords"),
)


def check_rank(indices, count, length):
    require(len(indices) == length == len(set(indices)), "Missing or duplicate position")
    require(all(type(i) is int and 0 <= i < count for i in indices), "Out-of-bounds prediction")


def verify_primary(target, order, row):
    if not row["included"]:
        return
    gold = set(target.evidence)
    require(len(gold) == len(target.evidence), "Duplicate gold invalidates independent check")
    for k in EVAL["ks"]:
        hits = gold.intersection(target.identifiers[j] for j in order[:k])
        require(row[f"all{k}"] == (hits == gold) and row[f"recall{k}"] == len(hits) / len(gold),
                "Independent check of complete and fractional evidence coverage failed")


def paired(left, right):
    pairs = [(a, b) for a, b in zip(left, right, strict=True) if a["included"]]
    require(pairs and all(a["key"] == b["key"] and b["included"] for a, b in pairs), "Pairing mismatch")
    diffs = [a["all10"] - b["all10"] for a, b in pairs]
    return dict(n=len(diffs), wins=diffs.count(1), ties=diffs.count(0), losses=diffs.count(-1),
                delta_all10=sum(diffs) / len(diffs),
                delta_recall10=sum(a["recall10"] - b["recall10"] for a, b in pairs) / len(pairs))


def one_panel(outputs):
    from protocol_metrics import summary
    overview = {}
    for name, records in outputs.items():
        result = summary(records)
        result["all10_count"] = sum(r["all10"] for r in records if r["included"])
        overview[name] = result
    return {
        "methods": overview,
        "paired": {f"{a} - {b}": paired(outputs[a], outputs[b]) for a, b in CONTRASTS},
    }


def conditional_summary(outputs, predicate):
    from protocol_metrics import summary
    return {name: summary([r for r in records if predicate(r)]) for name, records in outputs.items()}


def score(data_path, predictions):
    from protocol_metrics import evaluate
    merged = defaultdict(list)
    panels, per_query = {}, []
    off_budget = {variant: [] for variant in EVAL["questions"]}
    require(len(predictions) == len(BLOCKS), "Cannot score incomplete dialogue groups")
    for (spec, _, targets), block in zip(target_groups(data_path), predictions, strict=True):
        require(len(block) == spec["questions"], "Cannot score incomplete predictions")
        local = defaultdict(list)
        for target, row in zip(targets, block, strict=True):
            require(set(row) == set(EVAL["questions"]), "Incorrect query variants")
            n = len(target.identifiers)
            k = EVAL["anchor_k"]
            status = {}
            for variant in EVAL["questions"]:
                entry = row[variant]
                rankings = entry["ranked"]
                require(set(rankings) == set(EVAL["methods"]), "Incorrect or missing method")
                for method, ranked in rankings.items():
                    check_rank(ranked, n, k)
                    scored = evaluate(target, ranked, locomo=True, ks=tuple(EVAL["ks"]))
                    verify_primary(target, ranked, scored)
                    local[f"{method}.{variant}"].append(scored)
                    status[f"{method}.{variant}"] = scored.get("all10") if scored["included"] else None
                full = list(dict.fromkeys(entry["trace"]))
                require(all(type(i) is int and 0 <= i < n for i in entry["trace"]), "Invalid link trace")
                require(k <= len(full) <= n and full[:k] == rankings["amem"], "Trace mismatch")
                require(set(rankings["anchors"]).issubset(full), "Anchor absent in linked output")
                matched = entry["dense_matched"]
                check_rank(matched, n, len(full))
                require(matched[:k] == rankings["dense"], "Mismatched variable budget")
                if scored["included"]:
                    gold = set(target.evidence)
                    def coverage(order):
                        return int(gold.issubset({target.identifiers[i] for i in order}))
                    off_budget[variant].append(dict(
                        amem=coverage(full), dense=coverage(matched),
                        budget=len(full), entries=len(entry["trace"]),
                        changed=int(rankings["amem"] != rankings["anchors"]),
                        changed_set=int(set(rankings["amem"]) != set(rankings["anchors"])),
                    ))
            per_query.append(dict(key=target.key, kind=target.kind, included=scored["included"],
                                  missing_reference_count=scored["malformed"], all10=status))
        panels[spec["id"]] = one_panel(local)
        for name, rows in local.items():
            merged[name].extend(rows)
    result = {
        "contract": CONTRACT_SHA,
        "predictions_sha256": sha(canonical(predictions)),
        "overall": one_panel(merged),
        "by_block": panels,
        "by_kind": {str(k): conditional_summary(merged, lambda r: r["kind"] == str(k))
                    for k in range(1, 5)},
        "valid_ids_only": conditional_summary(merged, lambda r: not r["malformed"]),
        "variable_budget": {
            variant: {"n": len(entries), **{
                name: sum(r[name] for r in entries) / len(entries) for name in entries[0]
            }} for variant, entries in off_budget.items()
        },
    }
    require(result["overall"]["methods"][PRIMARY[0]]["n"] == sum(s["eligible"] for s in BLOCKS),
            "Eligibility drift")
    return result, per_query


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    limit_environment()
    guards(None)
    summary, rows = score(args.data, read(args.out / "predictions.json"))
    require(summary == read(args.out / "scores.json"), "Saved aggregate scores differ")
    require(rows == read(args.out / "outcomes.json"), "Saved per-question results differ")
    print("Recomputed all panels and paired outcomes", summary["overall"]["paired"][" - ".join(PRIMARY)])


if __name__ == "__main__":
    main()
