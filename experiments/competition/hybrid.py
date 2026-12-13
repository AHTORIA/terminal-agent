"""R09H minimal transfer. No generation, training, R04, query bank or stored answers."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "esmemeval")]
from ranking import bm25, rrf
from esm_data import SPLITS, gate, iter_public, require, sha, write_once

LOCK = "41fb7e071ac3219a5f25468b9b02e595194eec6ff858fa910cbc4b4cb45eaf6d"


def versions():
    paths = [HERE / "TRANSFER.md", HERE / "hybrid.py", HERE.parent / "ranking.py"]
    result = {p.name: sha(p.read_text(encoding="utf8")) for p in paths}
    require(result["TRANSFER.md"] == LOCK, "Different transfer contract")
    return result


def standard(values):
    mu = math.fsum(values) / len(values)
    sd = math.sqrt(math.fsum((v - mu)**2 for v in values) / len(values))
    return [(x - mu) / sd for x in values] if sd > 1e-12 else [0.] * len(values)


def combine_scores(lexical, dense):
    return [.4 * a + .6 * b for a, b in zip(standard(lexical), standard(dense), strict=True)]


def top(values):
    return sorted(range(len(values)), key=lambda i: (-values[i], -i))[:5]


def rank(query, turns, dates, dense):
    """Return five seeker-turn indices. Dense input is a single query's BGE scores."""
    require(len(turns) == len(dates) == len(dense) >= 5 and all(math.isfinite(s) for s in dense),
            "Invalid histories or scores")
    dates_to_indices = defaultdict(list)
    for i, day in enumerate(dates):
        dates_to_indices[day].append(i)
    docs = ["\n".join(turns[i] for i in group) for group in dates_to_indices.values()]
    day_max = [max(dense[i] for i in group) for group in dates_to_indices.values()]
    weights = combine_scores(bm25(query, docs), day_max)
    by_date = dict(zip(dates_to_indices, weights, strict=True))
    return top(rrf(dense, [by_date[d] for d in dates], offset=60))


def run(data, plan, split="dev", unlock=False):
    gate(split, unlock)
    receipt = json.loads((plan / "manifest.json").read_text(encoding="utf8"))
    cfg = receipt["configuration"]
    original = json.loads((data / split / "manifest.json").read_text(encoding="utf8"))
    require(cfg["split"] == split and cfg["membership"] == SPLITS[split] and cfg["encoder"] == "bge-small-en-v1.5"
            and cfg["public_sha256"] == original["queries_sha256"], "Wrong ESM1 plan")
    blob = (plan / "scores.json").read_bytes()
    require(sha(blob) == receipt["export_sha256"]["scores.json"], "Changed ESM1 scores")
    vectors = json.loads(blob)
    predictions = {}
    for key, text, history, dates in iter_public(data, split, unlock=unlock):
        row = vectors[key]
        predictions[key] = {
            "hybrid": rank(text, history, dates, row["bge"]),
            "weighted_turn": top(combine_scores(row["bm25"], row["bge"])),
            "bge": top(row["bge"]), "rrf": top(row["rrf"]), "bm25": top(row["bm25"]),
        }
    require(vectors.keys() == predictions.keys(), "Incomplete hybrid transfer")
    return dict(versions=versions(), split=split, source=sha(blob), rows=predictions)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "plan", "out"):
        cli.add_argument("--" + arg, type=Path, required=True)
    cli.add_argument("--split", choices=sorted(SPLITS), default="dev")
    cli.add_argument("--release-holdout", action="store_true")
    args = cli.parse_args()
    start = perf_counter()
    obj = run(args.data, args.plan, args.split, args.release_holdout)
    print("questions", len(obj["rows"]), "sha256", write_once(args.out, obj),
          "elapsed seconds", round(perf_counter() - start, 3))
