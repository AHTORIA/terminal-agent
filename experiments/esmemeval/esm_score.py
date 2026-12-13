"""Retrieval and abstention diagnostic. Gold annotations never enter a ranking policy."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from esm_data import (SPLITS, TYPES, gate, iter_public, read_cache, require,
                      sha, write_once)

NEG = "abstention"
K = 5


def avg(values):
    return round(mean(values), 8) if values else None


def ratio(yes, n):
    return {"n": n, "count": yes, "rate": round(yes / n, 8) if n else None}


def coverage(labels, keys):
    problem = Counter()
    for k in keys:
        problem.update(labels[k]["invalid"])
    return {
        "n": len(keys), "people": len({labels[k]["actor"] for k in keys}),
        "with_any_reference": sum(labels[k]["unique_count"] > 0 for k in keys),
        "with_visible_turn": sum(bool(labels[k]["indices"]) for k in keys),
        "all_references_visible": sum(bool(labels[k]["indices"]) and not labels[k]["invalid"] for k in keys),
        "unique_references_per_item_summed": sum(labels[k]["unique_count"] for k in keys),
        "duplicates_in_references": sum(labels[k]["raw_count"] - labels[k]["unique_count"] for k in keys),
        "visible_references": sum(len(labels[k]["indices"]) for k in keys),
        "unavailable_by_reason": dict(sorted(problem.items())),
    }


def recall(labels, pred, keys):
    gold, visible, ceiling, hit_any, hit_all = [], [], [], [], []
    actors = defaultdict(list)
    for k in keys:
        item = labels[k]
        hit = len(set(pred[k]).intersection(item["indices"]))
        refs, available = item["unique_count"], len(item["indices"])
        gold.append(hit / refs if refs else 0.0)
        ceiling.append(min(K, available) / refs if refs else 0.0)
        if available:
            visible.append(hit / available)
        hit_any.append(hit > 0)
        hit_all.append(0 < hit == refs)
        actors[item["actor"]].append(gold[-1])
    return {
        "n": len(keys), "actors": len(actors), "recall_at_5": avg(gold),
        "reference_ceiling_at_5": avg(ceiling),
        "persona_macro": avg([mean(x) for x in actors.values()]),
        "visible_only_recall_at_5": avg(visible), "n_with_visible": len(visible),
        "any_hit": ratio(sum(hit_any), len(keys)), "all_hit": ratio(sum(hit_all), len(keys)),
    }


def evaluate(annotations, predictions, lengths):
    """Validate the whole split, score zero through five user indices per item. No raw text required."""
    require(annotations.keys() == predictions.keys() == lengths.keys() and annotations, "Incomplete split")
    for key, row in annotations.items():
        chosen = predictions[key]
        require(isinstance(chosen, (tuple, list)) and len(chosen) <= K and
                all(type(i) is int and 0 <= i < lengths[key] for i in chosen) and
                len(set(chosen)) == len(chosen), "Invalid prediction indices")
        gold = row["indices"]
        require(row["kind"] in TYPES and len(gold) == len(set(gold))
                and all(type(i) is int and 0 <= i < lengths[key] for i in gold)
                and row["unique_count"] == len(gold) + sum(row["invalid"].values())
                and row["raw_count"] >= row["unique_count"], "Bad annotation")
    groups = {kind: sorted(k for k, v in annotations.items() if v["kind"] == kind) for kind in sorted(TYPES)}
    yes = sorted(k for k, v in annotations.items() if v["kind"] != NEG)
    no = groups[NEG]
    complete = [k for k in yes if annotations[k]["indices"] and not annotations[k]["invalid"]]
    return {
        "fully_visible_positive": recall(annotations, predictions, complete),
        "all_positive": recall(annotations, predictions, yes),
        "per_kind": {kind: recall(annotations, predictions, keys) for kind, keys in groups.items() if kind != NEG},
        "coverage_all": ratio(sum(bool(x) for x in predictions.values()), len(predictions)),
        "returned_on_abstention": ratio(sum(bool(predictions[k]) for k in no), len(no)),
        "empty_on_answerable": ratio(sum(not predictions[k] for k in yes), len(yes)),
    }


def auc(labels, confidence, keys):
    positive = [confidence[k] for k in keys if labels[k]["kind"] != NEG]
    negative = [confidence[k] for k in keys if labels[k]["kind"] == NEG]
    total = len(positive) * len(negative)
    if not total:
        return None
    return round(sum(int(a > b) + 0.5 * int(a == b) for a in positive for b in negative) / total, 8)


def confidence_diagnostic(labels, confidence):
    blocks = defaultdict(list)
    for k, v in labels.items():
        blocks[v["actor"]].append(k)
    areas = [auc(labels, confidence, keys) for keys in blocks.values()]
    return {"auroc": auc(labels, confidence, labels),
            "within_person_macro": avg([x for x in areas if x is not None]),
            "people_with_both": sum(x is not None for x in areas)}


def score_plan(root, split, unlock, plan):
    gate(split, unlock)
    info = json.loads((root / split / "manifest.json").read_text(encoding="utf8"))
    annotations = read_cache(root, split, "annotations", unlock=unlock)
    lengths = {k: len(h) for k, _, h, _ in iter_public(root, split, unlock=unlock)}
    manifest = json.loads((plan / "manifest.json").read_text(encoding="utf8"))
    cfg = manifest["configuration"]
    require(cfg["public_sha256"] == info["queries_sha256"] and cfg["membership"] == SPLITS[split]
            and cfg["cutoff"] == K, "Plan and probes disagree")
    expected = manifest["export_sha256"]
    vectors, selected = [], []
    for path, target in (("scores.json", vectors), ("top5.json", selected)):
        buf = (plan / path).read_bytes()
        require(sha(buf) == expected[path], "Changed plan")
        target.append(json.loads(buf))
    scores, top = vectors[0], selected[0]
    require(annotations.keys() == scores.keys() == top.keys() == lengths.keys(), "Not a full plan")
    results = {}
    for method in ("recent", "bm25", "bge", "rrf"):
        pred, best, gaps = {}, {}, {}
        for k, n in lengths.items():
            require(n >= K, "Insufficient history")
            if method == "recent":
                pred[k] = list(range(n - 1, n - 1 - K, -1))
                continue
            row = scores[k][method]
            require(len(row) == n and all(math.isfinite(x) for x in row), "Malformed score vector")
            indices = sorted(range(n), key=lambda i: (-row[i], -i))[:K]
            require(indices == top[k][method], "Mismatch in top-5")
            pred[k] = indices
            best[k] = row[indices[0]]
            gaps[k] = best[k] - row[indices[1]]
        metrics = evaluate(annotations, pred, lengths)
        if method != "recent":
            metrics["answerability_auc"] = {
                "top": confidence_diagnostic(annotations, best), "gap": confidence_diagnostic(annotations, gaps)}
        results[method] = metrics
    return {
        "dataset": info, "plan": manifest, "score_source_sha256_lf": sha(Path(__file__).read_text(encoding="utf8")),
        "coverage": {kind: coverage(annotations, [k for k, x in annotations.items() if x["kind"] == kind])
                     for kind in sorted(TYPES)},
        "methods": results,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--split", choices=sorted(SPLITS), default="dev")
    cli.add_argument("--release-holdout", action="store_true")
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    result = score_plan(args.data, args.split, args.release_holdout, args.plan)
    write_once(args.out, result)
    for key, metrics in result["methods"].items():
        print(key, metrics["fully_visible_positive"]["recall_at_5"], metrics["all_positive"]["recall_at_5"],
              metrics.get("answerability_auc"))
