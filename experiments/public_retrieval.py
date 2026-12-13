"""Reproducible retrieval-only benchmarks. Writes source offsets, never conversation content."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from rank_bm25 import BM25Okapi

from public_data import History, Probe, groups
from protocol_metrics import evaluate, summary
from ranking import bm25, order, rrf
from encoders import Encoder, BGE_EN, E5, MINI, RERANK


def sparse(history: History, probes: list[Probe]):
    source = BM25Okapi([doc.split(" ") for doc in history.texts])
    matrix = [source.get_scores(q.text.split(" ")) for q in probes]
    result = {"okapi": [np.argsort(line)[::-1].tolist() for line in matrix]}
    normal = [bm25(q.text, list(history.texts)) for q in probes]
    result["lex"] = [order(line) for line in normal]
    result["window"] = [list(reversed(range(len(history.texts)))) for _ in probes]
    return result, normal


def dense(history, probes, network: Encoder):
    # Fixed batches in chronological order. Quantization can depend on batch composition.
    docs = network.encode(history.texts)
    questions = network.encode([q.text for q in probes], query=True)
    return (questions @ docs.T).tolist()


def cross(history, probes, shortlist, network: Encoder, width):
    pairs = [(question.text, history.texts[j]) for question, ids in zip(probes, shortlist)
             for j in ids[:width]]
    logits = network.scores(pairs)
    position = 0
    reranked = []
    for ids in shortlist:
        k = min(width, len(ids))
        scores = logits[position:position + k]
        reranked.append([ids[i] for i in order(scores)] + ids[k:])
        position += k
    return reranked


def runs(hist, probes, models, width):
    preds, normal = sparse(hist, probes)
    if not models:
        return preds
    bge = dense(hist, probes, models[BGE_EN])
    e5 = dense(hist, probes, models[E5])
    preds["bge"] = [order(s) for s in bge]
    preds["e5"] = [order(s) for s in e5]
    preds["rrf"] = [order(rrf(a, b, c)) for a, b, c in zip(normal, bge, e5)]
    for name, key in ((MINI, "mini"), (RERANK, "bge-ce")):
        if name in models:
            preds[key] = cross(hist, probes, preds["rrf"], models[name], width)
    return preds


def digest(paths):
    h = hashlib.sha256()
    for path in paths:
        h.update(path.read_text(encoding="utf8").encode())
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=["locomo", "lme-turn", "lme-session"], required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--encoders", type=Path)
    parser.add_argument("--rerank", choices=["mini", "both", "off"], default="off")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--width", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not args.encoders and args.rerank != "off":
        parser.error("Choose an encoder directory before reranking")
    args.out.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).parent
    models = {}
    keys = [BGE_EN, E5] if args.encoders else []
    if args.rerank in ("mini", "both"):
        keys.append(MINI)
    if args.rerank == "both":
        keys.append(RERANK)
    signature = digest([here / file for file in ("public_data.py", "public_retrieval.py", "ranking.py",
                                                "encoders.py", "encoders.json", "protocol_metrics.py")])
    config = dict(track=args.track, models=keys, width=args.width, implementation=signature, numpy=np.__version__,
                  threads=args.threads)
    cfg = args.out / "settings.json"
    if args.resume:
        if json.loads(cfg.read_text(encoding="utf8")) != config:
            raise ValueError("Run version mismatch")
    elif any(args.out.iterdir()):
        raise ValueError("Choose an empty directory")
    else:
        cfg.write_text(json.dumps(config), encoding="utf8")
    for key in keys:
        models[key] = Encoder(args.encoders, key, args.threads)
    results = {}
    start = time.perf_counter()
    files = []
    for n, (corpus, probes, targets) in enumerate(groups(args.track, args.data)):
        path = args.out / f"group-{n:04d}.json"
        files.append(path)
        if not path.exists():
            stamp = time.perf_counter()
            before = {k: m.truncated for k, m in models.items()}
            orders = runs(corpus, probes, models, args.width)
            payload = dict(ms=round(1000 * (time.perf_counter() - stamp), 2),
                           truncations={k: m.truncated - before[k] for k, m in models.items()},
                           rankings={k: [o[:50] for o in v] for k, v in orders.items()})
            temp = path.with_suffix(".writing")
            temp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf8")
            temp.replace(path)
        payload = json.loads(path.read_text(encoding="utf8"))
        for name, orders in payload["rankings"].items():
            rows = results.setdefault(name, [])
            for target, one in zip(targets, orders, strict=True):
                rows.append(evaluate(target, one, locomo=args.track == "locomo", ks=(1, 5, 10, 50)))
        if n < 10 or n % 25 == 24:
            print(n + 1, round(time.perf_counter() - start, 1), "sec", flush=True)
    total = {}
    for name, rows in results.items():
        total[name] = {"overall": summary(rows), "by_kind": {
            g: summary([dict(r, included=bool(r["size"])) if args.track == "locomo" else r
                        for r in rows if r["kind"] == g]) for g in sorted(set(r["kind"] for r in rows))}}
        print(name, {k: round(v, 4) for k, v in total[name]["overall"].items()
                     if k in {"n", "recall5", "all5", "all10", "ndcg5"}}, flush=True)
    final = dict(settings=config, metrics=total, time_ms=sum(json.loads(f.read_text())["ms"] for f in files),
                 truncated={key: sum(json.loads(f.read_text())["truncations"][key] for f in files) for key in keys})
    (args.out / "summary.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
