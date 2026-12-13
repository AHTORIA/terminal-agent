"""R09R. Label-free day priors, fixed ESM1 and R04 candidate positions."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

from predict import (fingerprints, gate, load, load_scores, np, psutil, read_cache, require,
                     sha, threadpool_limits, write_once)
from local_support import order, rr
from deletion_predict import CONTRACT, HERE
from ranking import bm25

PROTOCOL = "849d5e90f20758cb71f21418799a2dfe815b40be6f2037a58eb0d34abf09ffc4"


def versions():
    files = [HERE / "RERANK.md", HERE / "rerank.py", HERE / "deletion_predict.py", HERE.parent / "ranking.py"]
    result = {f.name: sha(f.read_text(encoding="utf8")) for f in files}
    require(result["RERANK.md"] == PROTOCOL, "Changed R09R protocol")
    return result


def z(x):
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / x.std() if x.std() > 1e-12 else np.zeros_like(x)


def group(history, dates):
    unique, idx = np.unique(dates, return_inverse=True)
    pos = [np.flatnonzero(idx == j) for j in range(len(unique))]
    documents = ["\n".join(history[i] for i in block) for block in pos]
    return idx, pos, documents


def signals(query, bge, deleted, blocks, docs):
    angle = -np.asarray(deleted, dtype=float)
    v = np.asarray(bge)
    best = np.array([v[d].max() for d in blocks])
    lexical = np.asarray(bm25(query, docs))
    require(len(angle) == len(blocks) == len(lexical) and np.isfinite(angle).all(), "Bad day mapping")
    return {
        "I": angle, "shift": np.roll(angle, 1), "peak": best, "lexical": lexical,
        "mean": np.array([v[d].mean() for d in blocks]),
        "two": np.array([np.sort(v[d])[-2:].mean() for d in blocks]),
        "lse20": np.array([np.log(np.exp(20*v[d]).mean()) / 20 for d in blocks]),
        "hybrid40": .40 * z(lexical) + .60 * z(best),
        "hybrid50": .50 * z(lexical) + .50 * z(best),
    }


def competition(idx, values, bge, ce):
    """Same five-position budget, with and without the expanded CE pool."""
    ranks, days = {}, {}
    for name, row in values.items():
        days[name] = order(dict(enumerate(row)), k=min(len(row), 5))
        ranks["only_" + name] = order(dict(enumerate(row[idx])))
    for tag, pool in (("full", range(len(bge))), ("ce", ce.keys())):
        dense = rr({j: bge[j] for j in pool})
        if tag == "ce":
            point = rr(ce)
            dense = {j: point[j] + dense[j] for j in pool}
        ranks[tag + "_base"] = order(dense)
        for name, row in values.items():
            extra = rr({j: row[idx[j]] for j in pool})
            ranks[tag + "_" + name] = order({j: dense[j] + extra[j] for j in pool})
            if name == "I":
                for suffix, w in (("half", .5), ("double", 2.)):
                    ranks[tag + "_I_" + suffix] = order({j: dense[j] + w*extra[j] for j in pool})
    return ranks, days


def run(args):
    gate(args.split, args.release_holdout)
    locked = versions()
    original, deleted = load(args.predictions), load(args.deletion)
    require(original["split"] == deleted["split"] == args.split and original["versions"] == fingerprints()
            and deleted["parent"] == sha(args.predictions.read_bytes()) and deleted["protocol"] == CONTRACT
            and deleted["version"] == locked["deletion_predict.py"], "Wrong deletion panel")
    groups = read_cache(args.data, args.split, "queries", unlock=args.release_holdout)
    scores, _, ce, provenance = load_scores(args.data, args.split, args.plan, args.r04)
    require(all(original["upstream"][args.split][k] == v for k, v in provenance.items()), "Changed source")
    rows = {}
    for person in groups:
        idx, blocks, docs = group(person["history"], person["dates"])
        for key, query in person["queries"].items():
            bge = scores[key]["bge"]
            raw = signals(query, bge, deleted["scores"][key]["profile"], blocks, docs)
            ranks, days = competition(idx, raw, bge, ce[key][1])
            old = original["rows"][key]["ranks"]
            require(ranks["ce_base"] == old["ce+bge"] and ranks["full_base"] == old["bge"],
                    "R09 base ranking not preserved")
            require(key not in rows, "Duplicate question")
            rows[key] = dict(turns=ranks, days=days)
    require(rows.keys() == deleted["scores"].keys(), "Missing predictions")
    return dict(versions=locked, split=args.split, parent=sha(args.deletion.read_bytes()), rows=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for n in ("data", "plan", "r04", "predictions", "deletion", "out"):
        cli.add_argument("--" + n, type=Path, required=True)
    cli.add_argument("--split", choices=("dev", "holdout"), default="dev")
    cli.add_argument("--release-holdout", action="store_true")
    args = cli.parse_args()
    start = perf_counter()
    with threadpool_limits(limits=1):
        output = run(args)
    print("questions", len(output["rows"]), "sha256", write_once(args.out, output))
    print("elapsed seconds", round(perf_counter() - start, 3), "peak working set on Windows",
          getattr(psutil.Process().memory_info(), "peak_wset", None), "bytes")
