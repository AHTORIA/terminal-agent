"""R09H aggregate audit. Reconcile all nested experiments and study case imbalance."""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

from predict import gate, load, np, read_cache, require, sha, threadpool_limits, write_once
from esm_score import NEG, evaluate
from hybrid import HERE, versions
from rerank_score import primary


def verify_links(folder, split):
    """Verify saved prediction dependencies without loading any test questions."""
    def path(end):
        return folder / (split + end + ".json")

    def doc(end):
        return load(path(end))

    def digest(end):
        return sha(path(end).read_bytes())

    main_pred = doc("-predictions")
    require(main_pred["split"] == split and main_pred["versions"] == primary.fingerprints()
            and doc("")["predictions_sha256"] == digest("-predictions"), "Main chain broken")
    for sub, field, name in (("deletion", "prediction_sha256", "deletion_score.py"),
                             ("rank", "parent", "rerank_score.py"), ("style", "predictions", "style_score.py")):
        summary = doc("-" + sub)
        source = doc("-" + sub + "-predictions")
        require(summary["split"] == source["split"] == split
                and summary[field] == digest("-" + sub + "-predictions")
                and source["parent"] == digest("-deletion-predictions" if sub == "rank" else "-predictions"),
                "Broken auxiliary chain")
        require(sha((HERE / name).read_text(encoding="utf8")) in summary.values(), "Changed scoring program")
    transfer = doc("-hybrid-predictions")
    require(transfer["versions"] == versions() and transfer["split"] == split
            and transfer["source"] == main_pred["upstream"][split]["es_export"]["scores.json"],
            "Transfer source mismatch")
    return {path(post).name: digest(post) for post in (
        "", "-predictions", "-deletion", "-deletion-predictions", "-rank", "-rank-predictions",
        "-style", "-style-predictions", "-hybrid-predictions")}


def sign_flip(differences):
    """Two-sided exact sign flips; each individual contributes a single weight."""
    delta = np.asarray(differences, dtype=float)
    require(0 < len(delta) <= 12, "Unexpected number of independent blocks")
    signs = np.array(list(product((-1., 1.), repeat=len(delta))))
    p = float(np.mean(np.abs(signs @ delta) >= abs(delta.sum()) - 1e-12))
    return dict(assignments=len(signs), p_two_sided=p)


def imbalance(tpr, tnr, rates=(.05, .2, .5)):
    """Joint classification sensitivity under a hypothesized label shift."""
    rows = []
    for p in rates:
        rejected = (1-tpr) * (1-p) + tnr * p
        rows.append(dict(abstention_prior=p, accuracy=round((1-p)*tpr + p*tnr, 8),
                         abstention_signal_precision=round(p * tnr / rejected, 8) if rejected else None))
    return rows


def decision_metrics(labels, groups, pred):
    def counts(keys):
        pos = [k for k in keys if labels[k]["kind"] != NEG]
        neg = [k for k in keys if labels[k]["kind"] == NEG]
        return np.array([sum(bool(pred[k]) for k in pos), len(pos), sum(not pred[k] for k in neg), len(neg)])

    def ba(c):
        return (c[0]/c[1] + c[2]/c[3])/2 if c[1] and c[3] else None

    per = np.stack([counts(ks) for ks in groups.values()])
    merged = per.sum(axis=0)
    overall = ba(merged)
    require(overall is not None, "Both classes required")
    persons = [ba(c) for c in per if ba(c) is not None]
    valid = [ba(merged - c) for c in per if ba(merged - c) is not None]
    return dict(accuracy=round(float((merged[0]+merged[2])/(merged[1]+merged[3])), 8),
                balanced_accuracy=round(float(overall), 8),
                actor_mean_ba=round(float(mean(persons)), 8) if persons else None,
                n_eligible_people=len(persons), left_out_ba=[round(float(t), 8) for t in valid],
                per_person_tp_n_tn_n=per.tolist(), scenario=imbalance(float(merged[0]/merged[1]), float(merged[2]/merged[3])))


def reconstruct(folder, split, data, unlock):
    def doc(suffix):
        return load(folder / f"{split}{suffix}.json")

    groups, keys, ranks, gates, _, lengths, _ = primary.get_predictions(
        folder / f"{split}-predictions.json", data, split, unlock)
    rank = doc("-rank-predictions")["rows"]
    alt = doc("-hybrid-predictions")["rows"]
    require(rank.keys() == alt.keys() == set(keys), "Inconsistent populations")
    out = defaultdict(dict)
    for k in keys:
        require(all(ranks[m][k] == alt[k][m] for m in ("bge", "bm25", "rrf"))
                and ranks["ce+bge"][k] == rank[k]["turns"]["ce_base"]
                and rank[k]["turns"]["full_hybrid40"] == alt[k]["hybrid"], "Rank audit failure")
        for m, pred in alt[k].items():
            out[m][k] = pred
        for m, pred in rank[k]["turns"].items():
            out[m][k] = pred
        out["ce"][k] = ranks["ce"][k]
    return groups, lengths, out, gates


def score(folder, split, data, unlock):
    gate(split, unlock)
    chain = verify_links(folder, split)
    groups, lengths, methods, gates = reconstruct(folder, split, data, unlock)
    labels = read_cache(data, split, "annotations", unlock=unlock)
    require(labels.keys() == lengths.keys(), "Incomplete split")
    per_method = {k: primary.by_actor(labels, pred, groups) for k, pred in methods.items()}
    n = len(groups)
    draws = np.random.default_rng(1729).integers(n, size=(10000, n))
    comparison = {}
    for source, rivals in [
        ("hybrid", ["bge", "weighted_turn", "rrf", "bm25", "full_peak", "full_mean", "full_lexical",
                    "full_hybrid50", "ce", "ce_base"]),
        ("ce_hybrid40", ["ce_base", "hybrid", "ce_peak", "ce_hybrid50", "ce_I"]),
    ]:
        for rival in rivals:
            a, b = per_method[source], per_method[rival]
            diff = primary.contrast(a, b, draws)
            delta = np.asarray([x["recall_at_5"][0] - y["recall_at_5"][0] for x, y in zip(a, b, strict=True)])
            size = np.asarray([x["recall_at_5"][1] for x in a])
            norm = [float(v / s) for v, s in zip(delta, size, strict=True) if s]
            require(np.all(size < size.sum()) and norm, "Too few positive groups")
            comparison[source + "_minus_" + rival] = dict(
                recall=diff["recall_at_5"], visible=diff["fully_visible_recall"],
                left_out=((delta.sum()-delta) / (size.sum()-size)).round(8).tolist(),
                persona_macro_delta=round(mean(norm), 8), person_mean_flip=sign_flip(norm),
                person_sum_flip=sign_flip(delta))
    summary = {}
    for name, pred in methods.items():
        stats = evaluate(labels, pred, lengths)
        summary[name] = dict(all_positive=stats["all_positive"], visible=stats["fully_visible_positive"],
                             by_type={k: [r["n"], r["recall_at_5"]] for k, r in stats["per_kind"].items()})
    focus = comparison["hybrid_minus_bge"]
    passed = (focus["recall"]["difference"] >= .02 and focus["recall"]["ci95"][0] > 0
              and focus["visible"]["difference"] >= -.01
              and all(comparison["hybrid_minus_" + x]["recall"]["difference"] > 0 for x in
                      ("weighted_turn", "rrf", "full_peak", "full_lexical")))
    costs = {m: decision_metrics(labels, groups, chosen) for m, chosen in gates.items()}
    costs["always"] = decision_metrics(labels, groups, methods["ce"])
    costs["never"] = decision_metrics(labels, groups, dict.fromkeys(labels, []))
    return dict(versions=versions(), split=split, source=sha(Path(__file__).read_text(encoding="utf8")),
                parents=chain, people=list(groups), n=len(lengths),
                exact_hybrid_reconstruction=len(lengths), seed=1729, bootstrap=10000,
                methods=summary, passed=passed, decision=costs, contrast=comparison)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "folder", "out"):
        cli.add_argument("--" + arg, type=Path, required=True)
    cli.add_argument("--split", choices=("dev", "holdout"), default="dev")
    cli.add_argument("--release-holdout", action="store_true")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        out = score(args.folder, args.split, args.data, args.release_holdout)
    print(write_once(args.out, out), "agreement", out["exact_hybrid_reconstruction"], "pass", out["passed"])
    for k in ("hybrid_minus_bge", "hybrid_minus_weighted_turn", "ce_hybrid40_minus_ce_base"):
        print(k, out["contrast"][k]["recall"])
