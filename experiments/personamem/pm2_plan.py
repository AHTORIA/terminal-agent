"""PersonaMem-v2 32k query-only retrieval scores. No evaluation labels are imported.

Use --out to select a new or matching resumable directory outside the source
repository. JSON files contain only opaque keys, numerical scores and indices.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np

from pm2_data import CSV_SHA, LIST_SHA, REVISION, SPLIT_SHA, file_sha, iter_public, require, sha

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
from encoders import BGE_EN, Encoder
from ranking import bm25, rrf

METHODS = ("bm25", "bge", "rrf")
CUTOFF = 5


def ordering(scores):
    return sorted(range(len(scores)), key=lambda i: (-scores[i], -i))


def compact(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def dump(path, value):
    """Do not replace any user-managed file. Only atomically publish a complete new object."""
    data = compact(value) + "\n"
    if path.exists():
        require(path.read_text(encoding="utf8") == data, f"Conflicting previous output {path.name}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        handle.write(data.encode())
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def group(root, split, unlock):
    # query IDs kept only for scoring joins. No persona name or task-type feature.
    blocks = defaultdict(list)
    for key, query, history in iter_public(root, split, unlock=unlock):
        blocks[history].append((key, query))
    return [(sha("\n".join(k for k, _ in qs))[:20], history, qs) for history, qs in blocks.items()]


def rank_block(history, questions, encoder):
    """No options, gold or attributes; the released 32k text history is available in full."""
    t0 = time.perf_counter()
    count, over = encoder.calls, encoder.truncated
    values = {}
    docs = encoder.encode(list(history), batch=1)
    truncated_docs = encoder.truncated - over
    for key, query in questions:
        sparse = bm25(query, list(history))
        vector = encoder.encode([query], query=True, batch=1)[0]
        dense = (docs @ vector).tolist()
        values[key] = {"bm25": sparse, "bge": dense, "rrf": rrf(sparse, dense, offset=60)}
    return {
        "scores": values, "messages": len(history), "queries": len(values),
        "onnx_calls": encoder.calls - count, "truncated_documents": truncated_docs,
        "truncated_queries": encoder.truncated - over - truncated_docs,
        "wall_seconds": round(time.perf_counter() - t0, 4),
    }


def check_result(data, history, questions, config_hash):
    require(data["config"] == config_hash, "Checkpoint settings changed")
    rows = data["scores"]
    require(data["queries"] == len(rows) == len(questions), "Query count mismatch")
    require(data["messages"] == len(history), "Incorrect message count")
    require(set(rows) == {key for key, _ in questions}, "Unknown or missing question")
    require(data["checksum"] == sha(compact(rows)), "Changed partial output")
    for entry in rows.values():
        require(set(entry) == set(METHODS), "Missing method")
        for scores in entry.values():
            require(len(scores) == len(history) and all(math.isfinite(v) for v in scores),
                    "Bad score vector")
        require(rrf(entry["bm25"], entry["bge"], offset=60) == entry["rrf"], "Incorrect fusion")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=sorted(SPLIT_SHA), default="dev")
    parser.add_argument("--release-holdout", action="store_true")
    parser.add_argument("--encoders", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    require(args.split == "dev" or args.release_holdout, "Held-out identities remain sealed")
    groups = group(args.data, args.split, args.release_holdout)
    require(len(groups) == (50 if args.split == "dev" else 150), "Unexpected number of histories")
    files = [Path(__file__).resolve(), Path(__file__).with_name("pm2_data.py"), EXP / "ranking.py",
             EXP / "encoders.py", EXP / "encoders.json"]
    config = {
        "release": REVISION, "split": args.split, "people_sha": SPLIT_SHA[args.split],
        "data_sha": CSV_SHA, "tree_sha": LIST_SHA, "encoder": BGE_EN, "batch": 1,
        "threads": 2, "max_tokens": 512, "bm25_k1": 1.2, "bm25_b": 0.75, "rrf_offset": 60,
        "cutoff": CUTOFF, "ties": "higher index (later) first",
        "pool": "all user text with no deduplication, all roles except user excluded",
        "source_sha256_lf": {f.name: sha(f.read_text(encoding="utf8")) for f in files},
        "python": platform.python_version(), "numpy": np.__version__,
    }
    config_hash = sha(compact(config))
    chunks = args.out / "parts"
    if args.verify_only:
        require((args.out / "config.json").exists(), "Missing run")
    else:
        chunks.mkdir(parents=True, exist_ok=True)
        dump(args.out / "config.json", config)
    require(json.loads((args.out / "config.json").read_text(encoding="utf8")) == config,
            "Run configuration differs from checkpoint")
    totals, joined, top, lengths = defaultdict(float), {}, {}, []
    encoder = None
    for n, (gid, history, questions) in enumerate(groups, 1):
        part = chunks / (gid + ".json")
        if part.is_file():
            data = json.loads(part.read_text(encoding="utf8"))
        else:
            require(not args.verify_only, "Incomplete run")
            if encoder is None:
                encoder = Encoder(args.encoders, BGE_EN, threads=2, max_tokens=512)
            data = rank_block(history, questions, encoder)
            data.update(config=config_hash, checksum=sha(compact(data["scores"])))
            check_result(data, history, questions, config_hash)
            dump(part, data)
        check_result(data, history, questions, config_hash)
        for name, value in data.items():
            if name not in ("config", "scores", "checksum"):
                totals[name] += value
        lengths.append(len(history))
        for key, row in data["scores"].items():
            require(key not in joined, "Duplicate question")
            joined[key] = row
            top[key] = {method: ordering(row[method])[:CUTOFF] for method in METHODS}
        if n % 10 == 0:
            print(n, "of", len(groups), "groups verified", flush=True)
    if not args.verify_only:
        dump(args.out / "scores.json", joined)
        dump(args.out / "top5.json", top)
    for f, obj in (("scores.json", joined), ("top5.json", top)):
        require(file_sha(args.out / f) == sha(compact(obj) + "\n"), f"Changed export: {f}")
    manifest = {
        "configuration": config, "totals": {name: round(value, 4) if name == "wall_seconds" else int(value)
                                             for name, value in totals.items()},
        "people": len(groups), "messages_per_person_min": min(lengths), "messages_per_person_max": max(lengths),
        "export_sha256": {f: file_sha(args.out / f) for f in ("scores.json", "top5.json")},
    }
    if not args.verify_only:
        dump(args.out / "manifest.json", manifest)
    require(manifest == json.loads((args.out / "manifest.json").read_text(encoding="utf8")), "Invalid manifest")
    print(manifest["totals"], manifest["export_sha256"])


if __name__ == "__main__":
    main()
