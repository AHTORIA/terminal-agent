"""Build auditable ID-only retrieval plans for the official PersonaMem-v1 32k tasks."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "2"

import numpy as np

from pm_data import (FINGERPRINTS, K, LIMIT, REVISION, check_plan, clip, digest, fingerprint,
                     load, plan_for, require, visible, write_new)

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK))
from encoders import BGE_EN, Encoder
from ranking import bm25, rrf


def compute(inputs, contexts, encoder):
    vectors = {}
    query_vectors = {}
    selected = {}
    for item in inputs.values():
        candidates = visible(contexts[item.thread], item.stop)
        messages = [clip(t) for _, t in candidates]
        for message in messages:
            if message not in vectors:
                # Batch size one prevents activation-quantization coupling to future turns.
                vectors[message] = encoder.encode([message], batch=1)[0]
        if item.question not in query_vectors:
            query_vectors[item.question] = encoder.encode([item.question], query=True, batch=1)[0]
        dense = (np.stack([vectors[m] for m in messages]) @ query_vectors[item.question]).tolist()
        sparse = bm25(item.question, messages)
        selected[item.key] = {
            "none": [],
            "recent": [i for i, _ in candidates[-K:]],
            "bm25": plan_for(sparse, candidates),
            "bge": plan_for(dense, candidates),
            "rrf": plan_for(rrf(sparse, dense, offset=60), candidates),
        }
        if len(selected) % 100 == 0:
            print(len(selected), "items planned", flush=True)
    return selected, {"distinct_doc_vectors": len(vectors), "distinct_queries": len(query_vectors)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--encoders", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists(), "Choose a new plan path")
    start = time.perf_counter()
    inputs, contexts, _ = load(args.data)
    encoder = Encoder(args.encoders, BGE_EN, threads=2)
    selected, report = compute(inputs, contexts, encoder)
    plan = {
        "revision": REVISION, "data_sha256": FINGERPRINTS, "k": K, "clip": LIMIT,
        "encoder": BGE_EN, "encoder_config_sha256": digest((WORK / "encoders.json").read_bytes()),
        "forward_batch": 1, "threads": 2, "forward_calls": encoder.calls,
        "truncated_encodings": encoder.truncated, "wall_seconds": round(time.perf_counter() - start, 3),
        "selection_sha256": fingerprint(selected), "selected": selected, **report,
    }
    check_plan(inputs, contexts, plan)
    write_new(args.out, plan)
    print(json.dumps({k: v for k, v in plan.items() if k != "selected"}))


if __name__ == "__main__":
    main()
