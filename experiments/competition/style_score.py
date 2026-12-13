"""R09Q post-prediction diagnostics for lexical sensitivity and label imbalance."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from predict import gate, load, np, read_cache, require, sha, threadpool_limits, write_once
from esm_score import NEG, auc
from style import VARIANTS, variants, versions

SEED = 1729
B = 10_000


def abstention_ap(labels, values, keys):
    """Non-interpolated AP; group ties before updating precision or recall."""
    counts = defaultdict(Counter)
    for k in keys:
        counts[values[k]][labels[k]["kind"] == NEG] += 1
    hits, total, area = 0, 0, 0.
    # Low answerability means high evidence for abstention.
    for value, group in sorted(counts.items()):
        hits += group[True]
        total += sum(group.values())
        area += group[True] * hits / total
    return round(area / hits, 8) if hits else None


def classify(labels, keys, decisions):
    tp = sum(decisions[k] and labels[k]["kind"] != NEG for k in keys)
    tn = sum(not decisions[k] and labels[k]["kind"] == NEG for k in keys)
    n = sum(labels[k]["kind"] != NEG for k in keys)
    m = len(keys) - n
    return dict(n_answerable=n, n_abstain=m, answerable_returned=tp, abstain_empty=tn,
                accuracy=round((tp + tn) / (n + m), 8),
                balanced_accuracy=round(.5 * (tp / n + tn / m), 8) if m and n else None)


def paired(a, b):
    delta = np.asarray([x - y for x, y in zip(a, b, strict=True) if x is not None and y is not None])
    if not len(delta):
        return dict(n=0, difference=None, ci95=None)
    indices = np.random.default_rng(SEED).integers(len(delta), size=(B, len(delta)))
    return dict(n=len(delta), difference=round(float(delta.mean()), 8),
                ci95=np.quantile(delta[indices].mean(axis=1), [.025, .975]).round(8).tolist())


def describe(labels, keys, values, people, bounds=None, reference=None):
    area = [auc(labels, values, [k for k in person if k in keys]) for person in people.values()]
    good = [x for x in area if x is not None]
    result = dict(n=len(keys), answerable=sum(labels[k]["kind"] != NEG for k in keys),
                  pooled_auc=auc(labels, values, keys), inside=area, people_with_both=len(good),
                  within_auc=round(mean(good), 8) if good else None,
                  abstention_ap=abstention_ap(labels, values, keys))
    if not keys:
        return result
    if bounds is not None:
        result["brier"] = round(mean((values[k] - int(labels[k]["kind"] != NEG))**2 for k in keys), 8)
        result["fixed_half"] = classify(labels, keys, {k: values[k] >= .5 for k in keys})
        if reference is not None:
            actions = {k: values[k] >= bounds[k] for k in keys}
            result["original_gate"] = classify(labels, keys, actions)
            result["original_gate"]["flips"] = sum(actions[k] != (reference[k] >= bounds[k]) for k in keys)
    return result


def aligned(labels, people, meta, scores):
    # Match only *within* a person and never use matches to choose a prediction.
    strata = {}
    for mode in ("first", "length", "first_and_length"):
        rows = []
        for keys in people.values():
            pos = [k for k in keys if labels[k]["kind"] != NEG]
            neg = [k for k in keys if labels[k]["kind"] == NEG]
            pairs = [(i, j) for i in pos for j in neg
                     if (mode == "length" or meta[i][1] == meta[j][1])
                     and (mode == "first" or abs(meta[i][2] - meta[j][2]) <= 2)]
            if pairs:
                a = mean(float(scores[i] > scores[j]) + .5 * (scores[i] == scores[j]) for i, j in pairs)
                rows.append(dict(auc=a, n=len(pairs), unique_pos=len(set(i for i, _ in pairs)),
                                 unique_neg=len(set(j for _, j in pairs))))
        n = sum(r["n"] for r in rows)
        strata[mode] = dict(people=len(rows), pairs=n, pos=sum(r["unique_pos"] for r in rows),
                            neg=sum(r["unique_neg"] for r in rows),
                            macro=round(mean(r["auc"] for r in rows), 8) if rows else None,
                            micro=round(sum(r["auc"] * r["n"] for r in rows) / n, 8) if rows else None)
    return strata


def score(data, original, path, split, release):
    gate(split, release)
    obj, old = load(path), load(original)
    require(obj["versions"] == versions() and obj["split"] == old["split"] == split
            and obj["parent"] == sha(original.read_bytes()), "Wrong model source")
    query_groups = read_cache(data, split, "queries", unlock=release)
    meta, bounds, people, output = {}, {}, {}, defaultdict(dict)
    old_members = ["Q", "G", "T", "QG", "QTG", "QTGP", "QTGC", "QTGM", "raw_mean", "raw_ce"]
    for group in query_groups:
        person = sha("\n".join(sorted(group["queries"])))[:16]
        people[person] = sorted(group["queries"])
        thresholds = old["folds"][old["groups"][person]["fold"]]["thresholds"]
        for k, query in group["queries"].items():
            _, counts, first, n = variants(query)
            meta[k] = counts, first, n
            bounds[k] = thresholds["Qtext"]
            for method, value in obj["rows"][k].items():
                require(0 <= value <= 1, "Probability out of bounds")
                output[method][k] = value
            for method in old_members:
                output[method][k] = old["rows"][k]["scores"][method]
    keys = set(meta)
    require(keys == obj["rows"].keys() == old["rows"].keys() and
            all(v.keys() == keys for v in output.values()), "Incomplete probabilities")
    labels = read_cache(data, split, "annotations", unlock=release)
    require(keys == labels.keys(), "Different labels")
    ref = output["Qtext"]
    report, diffs = {}, {}
    for name, values in output.items():
        reuse = name.startswith("test_") or name == "Qtext"
        report[name] = describe(labels, keys, values, people, bounds if not name.startswith("raw_") else None,
                                ref if reuse else None)
    for name in output:
        diffs[name + "_minus_Qtext"] = paired(report[name]["inside"], report["Qtext"]["inside"])
    subsets, markers = {}, {}
    for family in ("neg", "cue", "date", "lead"):
        seen = {k for k in keys if meta[k][0][family]}
        markers[family] = {kind: sum((labels[k]["kind"] == NEG) == flag for k in seen)
                           for kind, flag in (("answerable", False), ("abstention", True))}
        if family != "lead":
            for cond, selected in (("without_", keys - seen), ("with_", seen)):
                subsets[cond + family] = describe(labels, selected, ref, people, bounds, ref)
    remove_all = {k for k in keys if not any(meta[k][0][m] for m in ("neg", "cue", "date"))}
    subsets["without_any_marker"] = describe(labels, remove_all, ref, people, bounds, ref)
    return dict(split=split, versions=obj["versions"], predictions=sha(path.read_bytes()),
                source_sha256_lf=sha(Path(__file__).read_text(encoding="utf8")),
                bootstrap=dict(seed=SEED, draws=B, unit="person"), people=list(people),
                constant_yes=classify(labels, keys, dict.fromkeys(keys, True)), n=len(keys),
                reconstruction=obj["max_abs_error"], markers=markers, scores=report,
                deltas=diffs, strata=subsets, matches=aligned(labels, people, meta, ref))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "predictions", "style", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--split", choices=("dev", "holdout"), default="dev")
    cli.add_argument("--release-holdout", action="store_true")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        out = score(args.data, args.predictions, args.style, args.split, args.release_holdout)
    print(write_once(args.out, out), out["markers"], out["matches"])
    for name, rec in out["scores"].items():
        print(name, rec["within_auc"], rec["abstention_ap"],
              rec.get("fixed_half", {}).get("balanced_accuracy"), rec.get("original_gate", {}).get("flips"))
