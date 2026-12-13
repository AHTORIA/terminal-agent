"""Memory-bounded, user-side LongMemEval retrieval with an ephemeral exact-text cache.

All features are local. The cache belongs outside the repository. No public text,
embeddings or gold identifiers are written to a ranked output.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from encoders import BGE_EN, E5, MINI, Encoder
from public_retrieval import digest
from protocol_metrics import evaluate, summary
from public_data import groups
from ranking import order, rrf, bm25
from paired import paired


def build(data, track):
    texts = {}
    docs, queries, pools, goals = [], [], [], []
    for history, probes, targets in groups(track, data):
        indices = []
        for text in history.texts:
            if text not in texts:
                texts[text] = len(docs)
                docs.append(text)
            indices.append(texts[text])
        pools.append(indices)
        queries.append(probes[0].text)
        goals.append(targets[0])
    return docs, queries, pools, goals


def save_json(path, obj):
    temp = path.with_suffix(".writing")
    temp.write_text(json.dumps(obj, separators=(",", ":")) + "\n", encoding="utf8")
    temp.replace(path)


def work_order(texts):
    # Sort by length for padding only, with ties in first-occurrence order.
    return sorted(range(len(texts)), key=lambda i: len(texts[i]))


def similarities(model, docs, queries, pools, batch, cache):
    start = time.perf_counter()
    ordered = work_order(docs)
    q = model.encode(queries, query=True, batch=batch)
    table = np.zeros((len(docs), q.shape[1]), dtype="float32")
    truncated = model.truncated
    step = batch * 64
    for a in range(0, len(docs), step):
        keys = ordered[a:a + step]
        path = cache / f"{model.name}-{a:07d}.npz"
        if path.is_file():
            with np.load(path, allow_pickle=False) as buf:
                if list(buf["ids"]) != keys or not np.isfinite(buf["embeddings"]).all():
                    raise ValueError("Cache mismatch")
                v = buf["embeddings"]
                clipped = int(buf["truncated"])
        else:
            before = model.truncated
            v = model.encode([docs[i] for i in keys], batch=batch)
            clipped = model.truncated - before
            temp = path.with_suffix(".writing")
            with temp.open("wb") as handle:
                np.savez(handle, ids=keys, embeddings=v, truncated=clipped)
            temp.replace(path)
        table[keys] = v
        truncated += clipped
        if a % (step * 4) == 0 or a + step >= len(docs):
            print(model.name, a + len(keys), "/", len(docs), round(time.perf_counter() - start, 1), flush=True)
    return [(table[keys] @ question).tolist() for keys, question in zip(pools, q, strict=True)], truncated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=["lme-turn", "lme-session"], required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--encoders", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--width", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("Use a private research cache outside the repository")
    if min(args.batch, args.threads, args.width) < 1:
        parser.error("Expected positive resource limits")
    args.out.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).parent
    signature = digest([here / file for file in ("public_data.py", "public_retrieval.py", "ranking.py",
                       "encoders.py", "encoders.json", "protocol_metrics.py", "lme_dense.py", "paired.py")])
    config = dict(track=args.track, models=[BGE_EN, E5, MINI], width=args.width, implementation=signature,
                  numpy=np.__version__, threads=args.threads, batch=args.batch)
    cfg = args.out / "settings.json"
    if args.resume:
        if json.loads(cfg.read_text(encoding="utf8")) != config:
            raise ValueError("Resume config mismatch")
    elif any(args.out.iterdir()):
        raise ValueError("Choose an empty directory")
    else:
        save_json(cfg, config)
    cache = args.out / "cache"
    cache.mkdir(exist_ok=True)
    times, truncations = {}, {}
    start = time.perf_counter()
    docs, questions, pools, targets = build(args.data, args.track)
    print("Unique", len(docs), "Queries", len(questions), "Total", sum(map(len, pools)), flush=True)
    times["read"] = time.perf_counter() - start
    raw = {}
    for key, name in (("bge", BGE_EN), ("e5", E5)):
        start_model = time.perf_counter()
        model = Encoder(args.encoders, name, args.threads)
        raw[key], truncations[key] = similarities(model, docs, questions, pools, args.batch, cache)
        times[key] = time.perf_counter() - start_model
        del model
    tick = time.perf_counter()
    raw["lex"] = [bm25(q, [docs[i] for i in ids]) for q, ids in zip(questions, pools, strict=True)]
    raw["rrf"] = [rrf(a, b, c) for a, b, c in zip(raw["lex"], raw["bge"], raw["e5"], strict=True)]
    times["lex_rrf"] = time.perf_counter() - tick
    matrix = {k: [order(row) for row in v] for k, v in raw.items()}
    save_json(cache / "raw-scores.json", raw)
    tick = time.perf_counter()
    reranker = Encoder(args.encoders, MINI, args.threads)
    matrix["mini"] = []
    for i, (q, ids, ranks) in enumerate(zip(questions, pools, matrix["rrf"], strict=True)):
        path = cache / f"ce-{i:03d}.json"
        if not path.exists():
            before = reranker.truncated
            scores = reranker.scores([(q, docs[ids[k]]) for k in ranks[:args.width]], batch=args.batch)
            save_json(path, {"scores": scores.tolist(), "truncated": reranker.truncated - before})
        obj = json.loads(path.read_text(encoding="utf8"))
        scores = obj["scores"]
        if len(scores) != min(args.width, len(ids)):
            raise ValueError("Wrong number of scores")
        truncations["mini"] = truncations.get("mini", 0) + obj["truncated"]
        matrix["mini"].append([ranks[k] for k in order(scores)] + ranks[args.width:])
        if i % 50 == 49:
            print("CE", i + 1, round(time.perf_counter() - tick, 1), flush=True)
    times["mini"] = time.perf_counter() - tick
    by_name = {name: [evaluate(goal, row[:50], locomo=False, ks=(1, 5, 10, 50))
                      for row, goal in zip(rankings, targets, strict=True)]
               for name, rankings in matrix.items()}
    estimates, contrasts = {}, {}
    for name, rows in by_name.items():
        estimates[name] = {"overall": summary(rows), "by_kind": {
            g: summary([r for r in rows if r["kind"] == g]) for g in sorted(set(r["kind"] for r in rows))}}
        print(name, {k: round(v, 5) for k, v in estimates[name]["overall"].items()
                     if k in {"n", "all5", "all10", "ndcg5"}}, flush=True)
        if name != "lex":
            contrasts[name] = paired([r["all5"] for r in rows if r["included"]],
                                     [r["all5"] for r in by_name["lex"] if r["included"]],
                                     [r["key"] for r in rows if r["included"]])
    save_json(args.out / "rankings.json", {m: [row[:50] for row in s] for m, s in matrix.items()})
    report = dict(settings=config, metrics=estimates, unique_docs=len(docs), total_docs=sum(map(len, pools)),
                  seconds=times, truncated=truncations, minus_lex=contrasts)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
