"""Source selection on ValidMem. This is not the authors' generative QA accuracy."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import time
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

from encoders import Encoder, BGE_EN, BGE_ZH, E5, RERANK
from fetch_public import verify
from ranking import bm25, rrf
from local_endpoint import file_sha

MODULE = Path(__file__).resolve().parents[1] / "examples/emotional-companion"
sys.path.insert(0, str(MODULE))
from core.admission import Version, choose, historical_intent


def end_day(row):
    expiry = re.fullmatch(r"(?:day_?)?(\d+)", str(row["expires_at"]))
    if expiry:
        return int(expiry[1])
    if row["type"] == "project-status":
        return int(row["created_day"]) + 14
    return None


def corpus(path):
    verify(path, "validmem")
    data = json.loads(path.read_text(encoding="utf8"))
    rows = {r["mem_id"]: r for r in data["memories"]}
    if len(rows) != 1393 or len(data["cases"]) != 466:
        raise ValueError("Unexpected version")
    return rows, data["cases"]


def pools(records, cases, seed: int, *, full=False):
    """Match the released 15-noise pool. Identifiers and type labels do not enter neural scoring."""
    rng = random.Random(seed)
    for row in cases:
        selected = set(records) if full else set().union(
            row["ground_truth"], row["superseded_decoys"], row["expired_decoys"], row["irrelevant_decoys"])
        if not full:
            others = [identifier for identifier in records if identifier not in selected]
            rng.shuffle(others)
            selected.update(others[:15])
        available = [i for i in selected if records[i]["created_day"] <= row["current_day"]]
        available.sort(key=lambda i: hashlib.sha256(f"{seed}/{i}".encode()).digest())
        if not set(row["ground_truth"]).issubset(available):
            raise ValueError("Evidence missing from pool")
        yield available


def pair_scores(out, repo, seeds, paths, threads=3, *, pool_function=pools):
    """Write one array per real encoder pass. No gold or metadata is fed to encoders."""
    records, cases = corpus(repo)
    indices = {name: list(pool_function(records, cases, name)) for name in seeds}
    doc = {key: i for i, key in enumerate(records)}
    qtext = [r["query"] for r in cases]
    docs = [r["description"] for r in records.values()]
    pools_to_score = [(q, mid) for q in range(len(cases))
                      for mid in sorted(set().union(*(indices[s][q] for s in seeds)))]
    # Ensure order is independent of the case gold labels and of the natural identifier order.
    pools_to_score.sort(key=lambda p: hashlib.sha256(f"{p[0]}|{p[1]}".encode()).digest())
    for name in (BGE_ZH, BGE_EN, E5, RERANK):
        dest = out / (name + ".json")
        if dest.exists():
            saved = json.loads(dest.read_text(encoding="utf8"))
            if saved["seeds"] != seeds or saved["inputs"] != len(pools_to_score):
                raise ValueError("Incompatible partial result")
            continue
        engine = Encoder(paths, name, threads)
        start = time.perf_counter()
        if name == RERANK:
            t = [(qtext[q], docs[doc[m]]) for q, m in pools_to_score]
            values = []
            for i in range(0, len(t), 512):
                values.extend(engine.scores(t[i:i + 512], batch=16).tolist())
                if i % 2048 == 0:
                    print("CE", i, len(t), round(time.perf_counter() - start, 1), flush=True)
        else:
            memories = engine.encode(docs)
            queries = engine.encode(qtext, query=True)
            values = [float(np.dot(queries[q], memories[doc[m]])) for q, m in pools_to_score]
        stamp = dict(seeds=seeds, inputs=len(values), truncated=engine.truncated, calls=engine.calls,
                     elapsed=round(time.perf_counter() - start, 3), model=name, scores=values)
        temp = dest.with_suffix(".incomplete")
        temp.write_text(json.dumps(stamp, separators=(",", ":")) + "\n", encoding="utf8")
        temp.replace(dest)
        print(name, len(values), stamp["elapsed"], "seconds", flush=True)
        del engine
    lookups = {key: dict(zip(pools_to_score,
                            json.loads((out / (key + ".json")).read_text(encoding="utf8"))["scores"], strict=True))
               for key in (BGE_EN, BGE_ZH, E5, RERANK)}
    predictions = []
    for seed in seeds:
        for i, ids in enumerate(indices[seed]):
            case = cases[i]
            text = qtext[i]
            rows = [records[m] for m in ids]
            docs = [row["description"] for row in rows]
            language = BGE_ZH if re.search(r"[\u3400-\u9fff]", text) else BGE_EN
            scores = {label: [lookups[model][(i, mid)] for mid in ids]
                      for label, model in [("bge", language), ("e5", E5), ("ce", RERANK)]}
            scores["bm25"] = bm25(text, docs)
            scores["rrf"] = rrf(scores["bm25"], scores["bge"], scores["e5"])
            offsets = {m: pos for pos, m in enumerate(ids)}
            edges = set()
            for pos, row in enumerate(rows):
                if row.get("supersedes") in offsets:
                    edges.add((offsets[row["supersedes"]], pos))
                if row.get("superseded_by") in offsets:
                    edges.add((pos, offsets[row["superseded_by"]]))
            predictions.append(dict(i=i, seed=seed, ids=ids, born=[int(r["created_day"]) for r in rows],
                                    last=[end_day(r) for r in rows], today=case["current_day"], links=sorted(edges),
                                    past=historical_intent(text), scores=scores))
    return predictions


def decide(payload, source, policy, intervention=""):
    links = payload["links"]
    expires = payload["last"]
    historical = payload["past"]
    if intervention == "no_edges":
        links = []
    if intervention == "no_expiry":
        expires = [None] * len(expires)
    if intervention == "current_only":
        historical = False
    if intervention == "shuffle_edges":
        permutation = list(range(len(expires)))
        random.Random(payload["i"] + 1337).shuffle(permutation)
        links = [(permutation[i], permutation[j]) for i, j in links]
    if intervention.startswith("drop-"):
        proportion = float(intervention.split("-")[1])
        rng = random.Random(payload["i"] + 2027)
        links = [pair for pair in links if rng.random() >= proportion]
    versions = [Version(score, born, last) for score, born, last in zip(
        payload["scores"][source], payload["born"], expires, strict=True)]
    index = choose(versions, links, payload["today"], policy=policy, historical=historical)
    if index is None:
        return None, -1e30
    return payload["ids"][index], versions[index].score


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--encoders", type=Path, required=True)
    cli.add_argument("--threads", type=int, default=3)
    cli.add_argument("--seeds", nargs="+", type=int, default=[42, 17, 701])
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    settings = dict(data=verify(args.data, "validmem"), seeds=args.seeds, program=file_sha(__file__),
                    policy=file_sha(MODULE / "core" / "admission.py"), threads=args.threads,
                    encoders=file_sha(Path(__file__).with_name("encoders.json")))
    identity = args.out / "config.json"
    if args.resume:
        if json.loads(identity.read_text()) != settings:
            raise ValueError("Incompatible resume")
    elif any(args.out.iterdir()):
        raise ValueError("Use an empty directory")
    else:
        identity.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf8")
    outputs = pair_scores(args.out, args.data, args.seeds, args.encoders, args.threads)
    with (args.out / "panels.jsonl").open("x", encoding="utf8", newline="\n") as f:
        for row in outputs:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    print("Cases x noise seeds", len(outputs), Counter(p["past"] for p in outputs))


if __name__ == "__main__":
    main()
