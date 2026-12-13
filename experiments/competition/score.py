"""R09 scoring. Requires complete immutable point predictions before test annotations."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from predict import SPLITS, fingerprints, gate, load, np, read_cache, require, sha, threadpool_limits, write_once
from esm_score import NEG, auc, evaluate, ratio
from person_folds import FAMILIES

B = 10_000
SEED = 1729


def get_predictions(path, data, split, unlock):
    gate(split, unlock)
    obj = load(path)
    require(obj["split"] == split and obj["membership"] == SPLITS[split] and obj["versions"] == fingerprints(),
            "Wrong or changed prediction file")
    queries = read_cache(data, split, "queries", unlock=unlock)
    groups = {}
    for row in queries:
        tag = sha("\n".join(sorted(row["queries"])))[:16]
        tags = obj["groups"][tag]
        require(len(tags["frequent"]) == len(row["history"])
                and all(type(x) is bool for x in tags["frequent"]), "Wrong frequency partition")
        require(tag not in groups, "Repeated test person")
        groups[tag] = sorted(row["queries"])
    keys = sorted(k for keys in groups.values() for k in keys)
    ranks, gates = defaultdict(dict), defaultdict(dict)
    margins, lengths, freq = defaultdict(dict), {}, {}
    expected_folds = 6 if split == "dev" else 1
    require(len(obj["folds"]) == expected_folds and len(set(keys)) == len(keys)
            and set(groups) == obj["groups"].keys() and obj["rows"].keys() == set(keys),
            "Missing groups or predictions")
    for t, qids in groups.items():
        group = obj["groups"][t]
        fold = obj["folds"][group["fold"]]
        require(fold["train_persons"] == (5 if split == "dev" else 6)
                and fold["test_persons"] == (1 if split == "dev" else 12), "Wrong training split")
        for k in qids:
            row = obj["rows"][k]
            require(row["person"] == t and row["scores"].keys() == fold["thresholds"].keys(), "Wrong source person")
            freq[k] = group["frequent"]
            lengths[k] = len(freq[k])
            for name, order in row["ranks"].items():
                require(len(order) == 5, "All non-selective controls must fill five slots")
                ranks[name][k] = order
            for name, score in row["scores"].items():
                boundary = fold["thresholds"][name]
                require(np.isfinite(score) and np.isfinite(boundary) and
                        (name.startswith("raw_") or name in FAMILIES and 0 <= score <= 1), "Bad classifier")
                margins[name][k] = score
                gates[name][k] = row["ranks"]["ce"] if score >= boundary else []
    require(all(k in gates for k in FAMILIES)
            and all(len(g) == len(keys) for g in list(ranks.values()) + list(gates.values())),
            "Missing methods or decisions")
    return groups, keys, ranks, gates, margins, lengths, freq


def topic_recall(labels, positions, freq, pos):
    n, found = [0, 0], [0, 0]
    for k in pos:
        for i in labels[k]["indices"]:
            layer = int(freq[k][i])
            n[layer] += 1
            found[layer] += int(i in positions[k])
    return {label: ratio(found[j], n[j]) for j, label in enumerate(("rare", "common"))}


def by_actor(labels, pred, groups, scores=None):
    rows = []
    for actor, keys in groups.items():
        pos = [k for k in keys if labels[k]["kind"] != NEG]
        neg = [k for k in keys if labels[k]["kind"] == NEG]
        ok = [k for k in pos if labels[k]["indices"] and not labels[k]["invalid"]]
        frac = {k: len(set(pred[k]) & set(labels[k]["indices"])) / max(1, labels[k]["unique_count"]) for k in pos}
        rec = {
            "recall_at_5": (sum(frac.values()), len(pos)),
            "fully_visible_recall": (sum(frac[k] for k in ok), len(ok)),
            "returned_on_abstention": (sum(bool(pred[k]) for k in neg), len(neg)),
            "empty_on_answerable": (sum(not pred[k] for k in pos), len(pos)),
        }
        if scores is not None:
            a = auc(labels, scores, keys)
            rec["within_auc"] = (a or 0., int(a is not None))
        rows.append(rec)
    return rows


def contrast(left, right, boot):
    """Paired actor resampling with a distinct denominator per endpoint."""
    result = {}
    for item in left[0]:
        counts = np.array([p[item][1] for p in left])
        require(np.array_equal(counts, [p[item][1] for p in right]), "Different denominators")
        diff = np.array([a[item][0] - b[item][0] for a, b in zip(left, right, strict=True)])
        den = counts[boot].sum(axis=1)
        draws = diff[boot].sum(axis=1)[den > 0] / den[den > 0]
        result[item] = {
            "difference": round(float(diff.sum() / counts.sum()), 8) if counts.sum() else None,
            "ci95": [round(float(v), 8) for v in np.quantile(draws, [.025, .975])] if draws.size else None,
            "valid_people": int((counts > 0).sum()), "invalid_draws": int((den == 0).sum()),
            "person_deltas": [round(float(x / n), 8) if n > 0 else None for x, n in zip(diff, counts, strict=True)],
        }
    return result


def auc_stats(labels, scores, blocks, keys):
    by_person = [r["within_auc"][0] if r["within_auc"][1] else None for r in blocks]
    good = [a for a in by_person if a is not None]
    return dict(pooled_auc=auc(labels, scores, keys),
                within_auc=round(mean(good), 8) if good else None,
                by_person=by_person, valid_people=len(good))


def smaller(metrics):
    return {"recall": metrics["all_positive"]["recall_at_5"],
            "recall_visible": metrics["fully_visible_positive"]["recall_at_5"],
            "coverage": metrics["coverage_all"],
            "returned_on_abstention": metrics["returned_on_abstention"],
            "empty_on_answerable": metrics["empty_on_answerable"]}


def score(path, data, split="dev", unlock=False):
    groups, keys, ranks, gates, margins, lengths, freq = get_predictions(path, data, split, unlock)
    # No annotations loaded before the entire prediction set has passed its basic integrity checks.
    labels = read_cache(data, split, "annotations", unlock=unlock)
    require(set(keys) == labels.keys() and len({m["actor"] for m in labels.values()}) == len(groups)
            and all(len({labels[k]["actor"] for k in qids}) == 1 for qids in groups.values()),
            "Person mix-up in scoring")
    pos = [k for k in keys if labels[k]["kind"] != NEG]
    n = len(groups)
    draws = np.random.default_rng(SEED).integers(0, n, (B, n))
    retrieval, blocks = {}, {}
    for name, chosen in ranks.items():
        metrics = evaluate(labels, chosen, lengths)
        metrics["topic_recall"] = topic_recall(labels, chosen, freq, pos)
        retrieval[name] = metrics
        blocks[name] = by_actor(labels, chosen, groups)
    retrieval_diff = {}
    for a, b in [("P", "bge"), ("M", "bge"), ("csls", "bge"), ("P10", "P"),
                 ("ce+P", "ce+bge"), ("ce+P", "ce"), ("ce+P", "ce+M"),
                 ("ce+P", "ce+csls"), ("ce+P10", "ce+P")]:
        delta = contrast(blocks[a], blocks[b], draws)
        retrieval_diff[a + "_minus_" + b] = {
            "changed_sets": sum(set(ranks[a][k]) != set(ranks[b][k]) for k in keys),
            "changed_positive_sets": sum(set(ranks[a][k]) != set(ranks[b][k]) for k in pos),
            "recall_at_5": delta["recall_at_5"], "fully_visible_recall": delta["fully_visible_recall"]}

    results, blocks = {}, {}
    gates["always_return"] = ranks["ce"]
    gates["always_empty"] = {k: [] for k in keys}
    for name, chosen in gates.items():
        blocks[name] = by_actor(labels, chosen, groups, margins.get(name))
        metrics = evaluate(labels, chosen, lengths)
        out = smaller(metrics)
        if name in margins:
            out.update(auc_stats(labels, margins[name], blocks[name], keys))
        if name in FAMILIES:
            out["brier"] = round(mean((margins[name][k] - int(labels[k]["kind"] != NEG))**2 for k in keys), 8)
            out["by_kind"] = {kind: item["recall_at_5"] for kind, item in metrics["per_kind"].items()}
        results[name] = out
    comparisons = {a + "_minus_" + b: contrast(blocks[a], blocks[b], draws) for a, b in
                   [("QTGP", "QTG"), ("QTGP", "QTGC"), ("QTGP", "QTGM"), ("QTGP", "QTGS"),
                    ("QTGP", "Q"), ("QG", "Q"), ("QT", "Q"), ("QTG", "Q"),
                    ("QTG", "QT"), ("QTG", "QG"), ("P", "G"), ("QP", "Q"), ("TG", "Q")]}
    main = comparisons["QTGP_minus_QTG"]
    passes = {
        "auc": main["within_auc"]["difference"] >= .03 and main["within_auc"]["ci95"][0] > 0
               and results["QTGP"]["within_auc"] > max(results[k]["within_auc"] for k in ("QTGC", "QTGM"))
               and results["QTGP"]["within_auc"] >= results["Q"]["within_auc"],
        "threshold": main["returned_on_abstention"]["difference"] <= -.05
                     and main["recall_at_5"]["difference"] >= -.01
                     and results["QTGP"]["empty_on_answerable"]["rate"] <= .15,
        "ranking": all(retrieval_diff[a]["recall_at_5"]["difference"] >= .02
                       and retrieval_diff[a]["recall_at_5"]["ci95"][0] > 0
                       and retrieval_diff[a]["fully_visible_recall"]["difference"] >= -.01
                       for a in ("ce+P_minus_ce+bge", "ce+P_minus_ce")),
    }
    return dict(protocol_sha256=fingerprints()["PROTOCOL.md"], split=split,
                score_sha256_lf=sha(Path(__file__).read_text(encoding="utf8")),
                parent_score_sha256_lf=sha((Path(__file__).resolve().parents[1] /
                                            "esmemeval/esm_score.py").read_text(encoding="utf8")),
                predictions_sha256=sha(path.read_bytes()), n=len(keys), positive=len(pos),
                abstention=len(keys) - len(pos), persons=list(groups),
                bootstrap=dict(unit="actor", seed=SEED, draws=B), gates=results,
                contrasts=comparisons, ranking=retrieval, rank_contrasts=retrieval_diff, passes=passes)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("predictions", "data", "out"):
        cli.add_argument("--" + arg, type=Path, required=True)
    cli.add_argument("--split", choices=("dev", "holdout"), default="dev")
    cli.add_argument("--release-holdout", action="store_true")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        outcome = score(args.predictions, args.data, args.split, args.release_holdout)
    print("score sha256", write_once(args.out, outcome))
    for k in ["Q", "QT", "QG", "QTG", "QTGP", "QTGC", "QTGM"]:
        r = outcome["gates"][k]
        print(k, r["within_auc"], r["recall"], r["returned_on_abstention"]["count"],
              r["empty_on_answerable"]["count"])
    print("frozen tests", outcome["passes"])
