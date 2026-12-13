"""Offline R13-v1 runner. Explicitly limited to two partitions of the project's dev group."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter, process_time

from dev import DESIGN, HERE, PM, groups, pm, require, scores
from estimate import choose, contrasts, summarize
from r13_score import audit, predict


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def block_external(event, args):
    if event in {"socket.connect", "socket.sendto", "socket.getaddrinfo", "socket.gethostbyname"}:
        raise RuntimeError("Offline experiment")


def compact(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, sort_keys=True, allow_nan=False)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write((compact(value) + "\n").encode("utf8"))


def code_hashes():
    files = [HERE / item for item in ("design.json", "PLAN.md", "bind.py", "intervene.py", "r13_score.py", "estimate.py",
                                      "run.py", "dev.py")]
    files += [PM / "pm2_data.py", PM / "pm2_labels.py", PM / "PM2_SPLIT.md", HERE.parent / "ranking.py"]
    return {p.name: pm.sha(p.read_text(encoding="utf8")) for p in files}


def fingerprint(report):
    return pm.sha(compact(report["statistics"]))


def freeze(pilot):
    result = json.loads(pilot.read_text(encoding="utf8"))
    require(result["stage"] == "pilot" and result["statistics"]["people"] == 20, "Only pilot may select")
    require(result["code"] == code_hashes() and result["statistics_sha"] == fingerprint(result),
            "Pilot has changed. Repeat before freezing.")
    return dict(protocol=DESIGN["id"], frozen_utc=utc(), code=code_hashes(),
                pilot_statistics_sha=fingerprint(result), binder=choose(result["statistics"]),
                methods=DESIGN["methods"], contrasts=DESIGN["contrasts"],
                alpha=.05, budget=DESIGN["budget"], sample_unit="person", cache=DESIGN["score_cache"])


def run(stage, data, cachefile, lock):
    import psutil
    start, cpu = perf_counter(), process_time()
    started = utc()
    process = psutil.Process()

    def memory():
        r = process.memory_info()
        require(r.rss < 400_000_000, "Exceeded RAM budget")
        return getattr(r, "peak_wset", r.rss)

    require(stage in ("pilot", "recheck"), "Forbidden split")
    code = code_hashes()
    if stage == "recheck":
        require(lock and lock["protocol"] == DESIGN["id"] and lock["code"] == code
                and lock["binder"] in DESIGN["methods"] and lock["contrasts"] == DESIGN["contrasts"]
                and lock["cache"] == DESIGN["score_cache"], "Invalid frozen protocol")
    cache = scores(cachefile) if cachefile else None
    completed = []
    # Complete all candidate decisions before decoding a single preference or snippet.
    for history, public, personal in groups(data, stage):
        del personal
        predictions, stress = predict(history, public, cache)
        completed.append((predictions, stress))
        memory()
    del cache
    trials = []
    for i, (history, public, personal) in enumerate(groups(data, stage)):
        pred, stress = completed[i]
        trials.append(dict(natural=audit(history, personal, pred), stress=stress))
        memory()
    require(len(trials) == len(completed) == (20 if stage == "pilot" else 30), "Missing people")
    result = summarize(trials)
    if lock and cachefile:
        result["contrasts"] = contrasts(trials, lock["binder"])
    peak = memory()
    if os.name == "posix":
        import resource
        peak = max(peak, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
                   (1 if sys.platform == "darwin" else 1024))
    require(peak < 400_000_000 and code_hashes() == code, "Resource or source drift")
    report = dict(stage=stage, protocol=DESIGN["id"], code=code,
                  cache=DESIGN["score_cache"] if cachefile else None,
                  retrieval="rrf" if cachefile else "bm25", group=DESIGN["inner_digest"][stage],
                  produced_utc=utc(), start_utc=started, wall_seconds=round(perf_counter()-start, 4),
                  cpu_seconds=round(process_time()-cpu, 4), python=platform.python_version(),
                  peak_bytes=peak, statistics=result, frozen_sha=pm.sha(compact(lock)) if lock else None)
    report["statistics_sha"] = fingerprint(report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "freeze", "recheck"))
    parser.add_argument("--data", type=Path, help="Local previously verified PersonaMem cache")
    parser.add_argument("--cache", type=Path, help="Frozen PM2 dev scores.json")
    parser.add_argument("--sparse-only", action="store_true", help="Secondary repeat with local BM25 only")
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.addaudithook(block_external)
    require(not args.out.exists(), "Use a new output file")
    if args.stage == "freeze":
        require(args.pilot is not None, "Need pilot summary")
        output = freeze(args.pilot)
        print("frozen binder", output["binder"])
    else:
        require(args.data and bool(args.cache) != args.sparse_only, "Choose frozen cache or sparse sensitivity")
        require(args.stage == "recheck" or not args.sparse_only, "Primary pilot requires fixed rankings")
        lock = None
        if args.stage == "recheck":
            require(args.lock and args.pilot, "Need the frozen design and pilot summary")
            lock = json.loads(args.lock.read_text(encoding="utf8"))
            check = freeze(args.pilot)
            require({**check, "frozen_utc": lock["frozen_utc"]} == lock, "Selection mismatch")
        output = run(args.stage, args.data, args.cache, lock)
        print(args.stage, output["statistics"]["people"], output["statistics"]["coverage"],
              output["statistics_sha"], output["wall_seconds"], output["peak_bytes"])
    write(args.out, output)


if __name__ == "__main__":
    main()
