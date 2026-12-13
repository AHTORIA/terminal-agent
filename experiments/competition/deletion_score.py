"""Score within-question day removals. No predictor imports this module."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from deletion_predict import CONTRACT, HERE, MODELS, RAW, check_contract
from predict import (fingerprints, gate, load, np, read_cache, require,
                     sha, threadpool_limits, write_once)

SEED = 1729
DRAWS = 10_000
STRATA = ("same_size", "same_size_char20", "nearest", "multiple_same_size")


def pairs(evidence_days, sizes, characters):
    """Each pair is (removed cited date, removed noncited date)."""
    controls = [i for i in range(len(sizes)) if i not in evidence_days]
    out = {s: [] for s in STRATA}
    if not controls:
        return out
    for d in sorted(evidence_days):
        diffs = {j: abs(sizes[d] - sizes[j]) for j in controls}
        best = min(diffs.values())
        for j in controls:
            if len(evidence_days) > 1:
                if diffs[j] == 0:
                    out["multiple_same_size"].append((d, j))
                continue
            if diffs[j] == best:
                out["nearest"].append((d, j))
            if diffs[j] == 0:
                out["same_size"].append((d, j))
                if 5 * abs(characters[d] - characters[j]) <= max(characters[d], characters[j]):
                    out["same_size_char20"].append((d, j))
    return out


def one(cases, scores, gate_value):
    """First average over all valid paired removals for this question."""
    gone, kept = np.array([(scores[d], scores[j]) for d, j in cases]).T
    delta = kept - gone
    report = {
        "preference": float(((delta > 0) + .5 * (delta == 0)).mean()),
        "ties": float((delta == 0).mean()), "mean_score_delta": float(delta.mean()),
    }
    if gate_value is not None:
        yes, alt = kept >= gate_value, gone >= gate_value
        report.update(correct=float((yes & ~alt).mean()), reverse=float((~yes & alt).mean()),
                      always_return=float((yes & alt).mean()), always_empty=float((~yes & ~alt).mean()))
    return report


def summarize(records):
    count = len(records)
    blocks = sorted({p for p, _, _ in records})
    if not count:
        return {"questions": 0, "people": 0, "pairs": 0, "status": "no qualifying pairs"}
    index = np.array([blocks.index(p) for p, _, _ in records])
    size = np.bincount(index)
    draws = np.random.default_rng(SEED).integers(len(blocks), size=(DRAWS, len(blocks)))
    den = size[draws].sum(axis=1)

    def statistic(arr):
        total = np.bincount(index, weights=np.asarray(arr))
        sample = total[draws].sum(axis=1) / den
        return {"value": round(float(total.sum() / count), 9),
                "ci95": np.quantile(sample, [.025, .975]).round(9).tolist(),
                "person_mean": (total / size).round(9).tolist()}

    full = {}
    for name in MODELS + RAW:
        row = {field: statistic([v[name][field] for _, _, v in records]) for field in records[0][2][name]}
        full[name] = row
    contrast = {}
    for a, b in [("QG", "mean"), ("QG", "Qtext"), ("G", "QG"), ("P", "mean"),
                 ("QP", "QG"), ("lse20", "mean"), ("lse20", "bge"), ("daily", "mean")]:
        contrast[a + "_minus_" + b] = statistic([v[a]["preference"] - v[b]["preference"] for _, _, v in records])
    return {"questions": count, "people": len(blocks), "pairs": sum(n for _, n, _ in records),
            "blocks": blocks, "questions_per_person": size.tolist(), "models": full, "diff": contrast}


def score(data, predictions, deletion, split, unlock):
    check_contract()
    gate(split, unlock)
    panel, full = load(deletion), load(predictions)
    require(panel["version"] == sha((HERE / "deletion_predict.py").read_text(encoding="utf8"))
            and panel["protocol"] == CONTRACT and panel["parent"] == sha(predictions.read_bytes())
            and full["versions"] == fingerprints() and full["split"] == panel["split"] == split,
            "Different prediction versions")
    rows = panel["scores"]
    groups = read_cache(data, split, "queries", unlock=unlock)
    meta = {}
    for group in groups:
        days = sorted(set(group["dates"]))
        date_index = [days.index(d) for d in group["dates"]]
        counts = Counter(date_index)
        chars = Counter()
        for d, text in zip(date_index, group["history"], strict=True):
            chars[d] += len(text)
        # Exposure metadata is never given to the predictor here.
        for key in group["queries"]:
            require(key not in meta and rows[key].keys() == set(MODELS + RAW)
                    and all(len(v) == len(days) and np.isfinite(v).all() for v in rows[key].values())
                    and len(set(rows[key]["Qtext"])) == 1, "Incomplete panel or pointwise leakage")
            meta[key] = date_index, [counts[d] for d in range(len(days))], [chars[d] for d in range(len(days))]
    require(rows.keys() == meta.keys() == full["rows"].keys()
            and panel["cases"] == sum(len(x["Qtext"]) for x in rows.values()), "Wrong predictions")
    labels = read_cache(data, split, "annotations", unlock=unlock)
    require(labels.keys() == meta.keys(), "Invalid labels")
    coverage = Counter()
    results = defaultdict(list)
    for key, label in labels.items():
        coverage["total"] += 1
        if label["kind"] == "abstention":
            coverage["abstention"] += 1
            continue
        coverage["positive"] += 1
        if not label["indices"] or label["invalid"]:
            coverage["incomplete_or_no_references"] += 1
            continue
        coverage["fully_visible"] += 1
        idx, sizes, chars = meta[key]
        cited = {idx[j] for j in label["indices"]}
        coverage["one_date" if len(cited) == 1 else "multiple_dates"] += 1
        actor = full["rows"][key]["person"]
        bounds = full["folds"][full["groups"][actor]["fold"]]["thresholds"]
        for name, sample in pairs(cited, sizes, chars).items():
            if sample:
                current = {m: one(sample, values, bounds.get(m) if m in MODELS else None)
                           for m, values in rows[key].items()}
                results[name].append((actor, len(sample), current))
    by_stratum = {s: summarize(results[s]) for s in STRATA}
    primary = by_stratum["same_size"]
    passes = False
    if primary["questions"]:
        require(primary["models"]["Qtext"]["preference"]["value"] == .5, "Query-only control changed")
        delta = primary["diff"]["QG_minus_mean"]
        passes = (primary["questions"] >= 20 and primary["people"] >= 4 and delta["value"] >= .03
                  and delta["ci95"][0] > 0 and primary["models"]["QG"]["correct"]["value"] >= .1)
    return {"split": split, "protocol": CONTRACT, "prediction_sha256": sha(deletion.read_bytes()),
            "score_sha256_lf": sha(Path(__file__).read_text(encoding="utf8")),
            "cases": panel["cases"], "max_original_score_error": panel["confirmation_max_abs_error"],
            "coverage": dict(coverage), "strata": by_stratum, "pass": passes,
            "bootstrap": dict(unit="actor", seed=SEED, draws=DRAWS)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for n in ("data", "predictions", "deletion", "out"):
        cli.add_argument("--" + n, type=Path, required=True)
    cli.add_argument("--split", choices=("dev", "holdout"), default="dev")
    cli.add_argument("--release-holdout", action="store_true")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        result = score(args.data, args.predictions, args.deletion, args.split, args.release_holdout)
    print(write_once(args.out, result), result["coverage"], "pass", result["pass"])
    for name, stat in result["strata"].items():
        print(name, stat["questions"], stat["people"], stat["pairs"],
              {k: q["preference"]["value"] for k, q in stat.get("models", {}).items()})
