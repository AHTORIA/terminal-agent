"""ESM1-Q. Formula-level query performance predictors on a frozen ESM1 plan.

Reference: Holdcroft, Abdallah and Jatowt (EMNLP 2026), section 3.3.
No upstream source code, API calls, threshold fitting or new model calls.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev, pvariance

from esm_data import SPLITS, gate, iter_public, read_cache, require, sha, write_once
from esm_score import K, NEG

SEED = 1729
DRAWS = 10_000
REFERENCE = "https://aclanthology.org/2026.emnlp-main.517/"
CODE = "c4343947bf80498f8aed7b25764c5081e6804c07"


def signals(descending):
    require(len(descending) == K and all(math.isfinite(x) for x in descending)
            and all(a >= b for a, b in zip(descending, descending[1:])), "Need five sorted scores")
    first = descending[0]
    sigma = pstdev(descending)
    denom = mean(map(abs, descending))
    variance_max = max(pvariance(descending[:i]) for i in range(2, K + 1))
    return {
        "MaxScore": first, "Gap2": first - descending[1], "Gap5": first - descending[-1],
        "TopKStd": sigma, "LSMV": first * sigma, "NQC": sigma / denom if denom else 0.0,
        "MaxIterativeVariance": variance_max, "MaxIterativeStd": math.sqrt(variance_max),
    }


def matrix(labels, confidence, actors):
    """Block (a,b) compares positives from person a with negatives from person b."""
    people = sorted({actors[k] for k in labels})
    pos, neg = defaultdict(list), defaultdict(list)
    for k, eligible in labels.items():
        (pos if eligible else neg)[actors[k]].append(confidence[k])
    wins, totals = [], []
    for a in people:
        for b in people:
            totals.append(len(pos[a]) * len(neg[b]))
            wins.append(sum(int(p > n) + .5 * int(p == n) for p in pos[a] for n in neg[b]))
    return wins, totals, len(people)


def mu(values):
    return round(mean(values), 8) if values else None


def aggregate(block):
    wins, totals, n = block
    diagonal = [wins[i] / totals[i] for i in range(0, n * n, n + 1) if totals[i]]
    return {
        "auroc": round(sum(wins) / sum(totals), 8) if sum(totals) else None,
        "persona_macro_within": mu(diagonal), "within_actors_with_both": len(diagonal),
        "total_pairs": sum(totals),
    }


def quantile(arr, level):
    h = (len(arr) - 1) * level
    i = int(h)
    return round(arr[i] + (arr[min(i + 1, len(arr) - 1)] - arr[i]) * (h - i), 8)


def compare(blocks, draws=DRAWS):
    base, total, n = blocks["MaxScore"]
    require(n > 0, "Empty label set")
    deltas = {}
    for key in ("Gap5", "LSMV"):
        hit, counts, m = blocks[key]
        require(m == n and total == counts, "Unpaired confidence comparison")
        deltas[key] = [a - b for a, b in zip(hit, base)]
    rng = random.Random(SEED)
    bootstrap = {key: [] for key in deltas}
    if sum(total):
        for _ in range(draws):
            sample = rng.choices(range(n), k=n)
            # Enumerate all ordered block comparisons, counting repeated people with multiplicity.
            idx = [i * n + j for i in sample for j in sample]
            den = sum(total[i] for i in idx)
            if den:
                for key, diff in deltas.items():
                    bootstrap[key].append(sum(diff[i] for i in idx) / den)
    result = {}
    for key, diff in deltas.items():
        values = sorted(bootstrap[key])
        result[key + "_minus_MaxScore"] = {
            "difference": round(sum(diff) / sum(total), 8) if sum(total) else None,
            "ci95": [quantile(values, q) for q in (0.025, 0.975)] if values else None,
            "invalid_draws": draws - len(values),
        }
    return result


def endpoints(tags, selected):
    answerable = {k: a["kind"] != NEG for k, a in tags.items()}
    retrieval = {k: bool(set(selected[k]).intersection(a["indices"])) for k, a in tags.items()}
    return {
        "answerable": answerable,
        "any_visible_evidence_hit": retrieval,
        "hit_among_answerable": {k: retrieval[k] for k, yes in answerable.items() if yes},
        "all_hit_among_fully_visible_answerable": {
            k: set(a["indices"]).issubset(selected[k]) for k, a in tags.items()
            if answerable[k] and a["indices"] and not a["invalid"]
        },
    }


def score(root, plan, split="dev", unlock=False):
    gate(split, unlock)
    meta = json.loads((plan / "manifest.json").read_text(encoding="utf8"))
    public = json.loads((root / split / "manifest.json").read_text(encoding="utf8"))
    require(meta["configuration"]["public_sha256"] == public["queries_sha256"]
            and meta["configuration"]["membership"] == SPLITS[split], "Wrong retrieval plan")
    scores_raw = (plan / "scores.json").read_bytes()
    fingerprint = sha(scores_raw)
    require(fingerprint == meta["export_sha256"]["scores.json"], "Modified retrieval scores")
    scores = json.loads(scores_raw)
    lengths = {k: len(h) for k, _, h, _ in iter_public(root, split, unlock=unlock)}
    require(scores.keys() == lengths.keys(), "Missing items")
    predictors = {}
    for method in ("bm25", "bge", "rrf"):
        confidence, top = defaultdict(dict), {}
        for k, row in scores.items():
            values = row[method]
            require(len(values) == lengths[k] and all(math.isfinite(x) for x in values), "Invalid score vector")
            indices = sorted(range(len(values)), key=lambda i: (-values[i], -i))[:K]
            top[k] = indices
            for signal, val in signals([values[i] for i in indices]).items():
                confidence[signal][k] = val
        predictors[method] = confidence, top
    tags = read_cache(root, split, "annotations", unlock=unlock)
    require(tags.keys() == lengths.keys(), "Missing annotations")
    actors = {k: v["actor"] for k, v in tags.items()}
    result = {}
    for method, (confidence, top) in predictors.items():
        rows = {}
        for endpoint, labels in endpoints(tags, top).items():
            blocks = {key: matrix(labels, values, actors) for key, values in confidence.items()}
            metrics = {key: aggregate(block) for key, block in blocks.items()}
            rows[endpoint] = {"n": len(labels), "positives": sum(labels.values()), "metrics": metrics}
            if method == "bge" and endpoint in {"answerable", "any_visible_evidence_hit"}:
                rows[endpoint]["paired_persona_bootstrap"] = compare(blocks)
        result[method] = rows
    return {"reference": REFERENCE, "reference_code": CODE, "split": split, "membership": SPLITS[split],
            "data_sha256": public["source_sha256"], "scores_sha256": fingerprint,
            "labels_sha256": public["annotations_sha256"], "cutoff": K, "seed": SEED, "draws": DRAWS,
            "script_sha256_lf": sha(Path(__file__).read_text(encoding="utf8")), "results": result}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--split", choices=sorted(SPLITS), default="dev")
    cli.add_argument("--release-holdout", action="store_true")
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    report = score(args.data, args.plan, args.split, args.release_holdout)
    write_once(args.out, report)
    for method, rows in report["results"].items():
        for endpoint, values in rows.items():
            print(method, endpoint, values["positives"], values["n"],
                  {k: z["auroc"] for k, z in values["metrics"].items() if k in ("MaxScore", "Gap5", "LSMV")})
            if "paired_persona_bootstrap" in values:
                print(values["paired_persona_bootstrap"])
