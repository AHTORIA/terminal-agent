"""Label-free CPU encodings of the R10 user-side observation only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path[:0] = [str(EXP / "dynamics"), str(EXP)]
from encoders import BGE_EN, E5, MINI, RERANK, Encoder
from event_data import decode, crossed
from event_panels import digest, save

MODELS = dict(bge=BGE_EN, e5=E5, mini=MINI, rerank=RERANK)


def sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def inventory(data, split, unlock):
    # No counts, positions or validation grouping are given to the encoder.
    base = (x for x, _ in decode(data, split, unlock))
    extra = (x for _, cells, _ in crossed(data, split, unlock) for x, _ in cells or ())
    return sorted({(x.topic, x.actions, t) for examples in (base, extra)
                   for x in examples for t in x.turns}, key=digest)


def queries(topic, actions):
    return (topic, *actions, *(f"{a} for my {topic}" for a in actions),
            *(f"What is a reason to choose {a} for my {topic}?" for a in actions),
            *(f"What is a reason to avoid {a} for my {topic}?" for a in actions))


def contract(model, split, slots):
    import onnxruntime as ort
    return dict(version=1, model=model, split=split, slots=len(slots), fingerprint=digest(slots),
                files={p.name: sha(p) for p in (Path(__file__), EXP/"encoders.py", EXP/"fetch_encoders.py",
                                                 EXP/"encoders.json", EXP/"dynamics/event_data.py",
                                                 EXP/"dynamics/event_panels.py", EXP/"dynamics/upstream.py",
                                                 EXP/"dynamics/fetch.py", EXP/"dynamics/pins.json")},
                packages=[np.__version__, ort.__version__], threads=1, batch=1)


def read(path, slots, model, split):
    values = json.loads(path.read_bytes())
    if values["contract"] != contract(model, split, slots):
        raise ValueError("Archive or code mismatch")
    rows = values["rows"]
    if digest(rows) != values["digest"] or len(rows) != len(slots):
        raise ValueError("Panel checksum mismatch")
    if not all(len(row) == 9 and np.isfinite(row).all() for row in rows):
        raise ValueError("Truncated or nonfinite panel")
    return dict(zip(slots, rows, strict=True)), values["cost"]


def run(root, slots, model, split, out):
    s = perf_counter()
    encoder = Encoder(root, MODELS[model], threads=1)
    requests = sorted({(q, t) for topic, actions, t in slots for q in queries(topic, actions)}, key=digest)
    ready = perf_counter()
    print("pairs", len(requests), flush=True)
    if model in ("mini", "rerank"):
        values = {}
        for start in range(0, len(requests), 128):
            part = requests[start:start+128]
            values.update(zip(part, encoder.scores(part, batch=1).tolist(), strict=True))
            print("complete", len(values), flush=True)
    else:
        def vectors(texts, query):
            items = sorted(set(texts))
            return dict(zip(items, encoder.encode(items, query=query, batch=1).astype(np.float64), strict=True))
        qv = vectors([q for q, _ in requests], True)
        tv = vectors([t for _, t in requests], False)
        values = {(q, t): float(qv[q] @ tv[t]) for q, t in requests}
    rows = [[values[q, t] for q in queries(topic, actions)] for topic, actions, t in slots]
    if encoder.truncated:
        raise ValueError("Unexpected truncation")
    cost = dict(calls=encoder.calls, unique_pairs=len(requests), slots=len(rows), load_s=ready-s,
                inference_s=perf_counter()-ready, truncated=encoder.truncated)
    out.parent.mkdir(parents=True, exist_ok=True)
    save(out, dict(contract=contract(model, split, slots), rows=rows, digest=digest(rows), cost=cost))
    print(read(out, slots, model, split)[1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--encoders", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--models", nargs="+", choices=MODELS, required=True)
    p.add_argument("--split", choices=["dev","holdout"], default="dev")
    p.add_argument("--release-holdout", action="store_true")
    args = p.parse_args()
    if args.release_holdout != (args.split == "holdout"):
        p.error("Holdout requires explicit authorization")
    if args.out.resolve().is_relative_to(EXP.parent):
        p.error("Local feature cache must be outside repository")
    slots = inventory(args.data, args.split, args.release_holdout)
    for name in args.models:
        run(args.encoders, slots, name, args.split, args.out / f"{name}.json")
