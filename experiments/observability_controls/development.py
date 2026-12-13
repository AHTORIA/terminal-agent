"""R31 public-development calibration and audit. Never imports a protected module directly."""
from __future__ import annotations
import os
import sys
from pathlib import Path
from collections import defaultdict
from functools import partial
from hashlib import sha256
import json
import argparse
from importlib.metadata import version

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import numpy as np
import methods
from benchmarks.observability.api import evaluate, score, encode


def metrics(items):
    clusters = defaultdict(list)
    for row, result in items:
        clusters[row["cluster"]].append(score(result, row["delta"]))
    names = ("covered", "interval_score", "width", "declared", "wrong", "correct",
             "absolute_error", "squared_error", "failed")
    groups = list(clusters.values())
    out = {k: float(np.mean([np.mean([s[k] for s in g]) for g in groups])) for k in names}
    out["conditional_error"] = out["wrong"]/out["declared"] if out["declared"] else None
    return dict(n=len(items), clusters=len(groups), **out)


def by_budget(items):
    return {str(b): metrics([(r, s) for r, s in items if r["budget"] == b]) for b in (0., .125, .375)}


def runtime(times):
    return {"mean_ms": np.mean(times)/1e6, "median_ms": np.median(times)/1e6,
            "p95_ms": np.percentile(times, 95)/1e6, "max_ms": np.max(times)/1e6}


def calibration(obs, options):
    mass = methods._posterior(obs, **options)
    return dict(**methods._summarize(mass), meta=dict(mass=mass.tolist()))


def collect(callbacks):
    times = {}
    output = evaluate("dev", callbacks, timings=times)
    for method in callbacks:
        seen = {}
        for r in output:
            s = encode(r["predictions"][method])
            if seen.setdefault(r["obs_sha256"], s) != s:
                raise AssertionError("Unequal predictions for identical observations")
    return output, times


def tune(shape):
    rows, timings = collect({"posterior": partial(calibration, options=dict(shape=shape))})
    results = []
    for a in (0., .125, .375):
        current = [r for r in rows if r["valid"] and r["budget"] == a]
        for scale in (1., 1.125, 1.25, 1.375, 1.5, 1.625, 1.75, 2.):
            def convert(r):
                est = r["predictions"]["posterior"]
                return est if est["failed"] else methods._summarize(np.asarray(est["meta"]["mass"]), scale)
            stats = metrics([(r, convert(r)) for r in current])
            results.append(dict(shape=shape, scale=scale, budget=a, **stats))
    return dict(search=results, times=runtime(timings["posterior"]))


def verify(archive=None):
    records, timings = collect(methods.METHODS)
    report = {}
    for method in methods.METHODS:
        report[method] = {
            k: by_budget([(r, r["predictions"][method]) for r in records if r["valid"] == flag])
            for k, flag in (("in_model", True), ("stress", False))}
        report[method]["timing"] = runtime(timings[method])
    report["total_timing"] = runtime(np.sum(list(timings.values()), axis=0))
    if archive:
        archive.mkdir(parents=True, exist_ok=False)
        # Public development records only. Separate timings from reproducible outputs.
        (archive/"predictions.json").write_bytes(encode(records))
        (archive/"timings.json").write_bytes(encode(timings))
    return dict(results=report, rows_sha256=sha256(encode(records)).hexdigest(),
                methods_sha256=sha256((HERE/"methods.py").read_bytes()).hexdigest(),
                python=sys.version.split()[0], numpy=version("numpy"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shapes", type=float, nargs="+")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--archive", type=Path, help="Keep full development audit rows separately")
    args = parser.parse_args()
    output = [tune(shape) for shape in args.shapes] if args.shapes else verify(args.archive)
    text = json.dumps(output, allow_nan=False, sort_keys=True, indent=2)
    if args.out:
        with args.out.open("x", encoding="utf8", newline="\n") as f:
            f.write(text + "\n")
    else:
        print(text)
