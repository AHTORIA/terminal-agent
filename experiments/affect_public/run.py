"""Recompute or verify public aggregate receipts without calling inference."""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

from data import HERE, PINS, ROOT, WORK, require, source


def source_receipts():
    paths = [HERE / name for name in ("pins.json", "PROTOCOL.md", "FOLLOWUP.md", "requirements.txt",
                                       "data.py", "emotion.py", "goals.py", "rubrics.py", "timing.py",
                                       "extra.py", "local.py", "run.py")]
    paths += [ROOT / "examples/emotional-companion/core" / name
              for name in ("support.py", "schema.py", "timeline.py", "purpose.py")]
    paths += [HERE.parent / "local_endpoint.py"]
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_text("utf-8").encode()).hexdigest()
            for p in paths}


def resources(start, cpu):
    import psutil
    mem = psutil.Process().memory_info()
    if hasattr(mem, "peak_wset"):
        peak_bytes = mem.peak_wset
    else:
        import resource
        peak_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if platform.system() != "Darwin":
            peak_bytes *= 1024
    return {"wall_seconds": round(time.perf_counter() - start, 3),
            "cpu_seconds": round(time.process_time() - cpu, 3),
            "peak_rss_mib": round(peak_bytes / 2**20, 2),
            "platform": platform.system(), "python": platform.python_version(),
            "versions": {k: version(k) for k in ("numpy", "scipy", "scikit-learn", "psutil", "httpx", "pydantic",
                                                "typing-extensions")}}


def compute():
    start, cpu = time.perf_counter(), time.process_time()
    import emotion
    import extra
    import goals
    import rubrics
    import timing
    for name in PINS:
        source(name)
    result = {"sources_lf_utf8": source_receipts()}
    for name, function in (("empath", rubrics.analyze_empath), ("emobench", emotion.analyze),
                           ("echo_preferred_minus_other", extra.echo_difference),
                           ("mental_health", rubrics.analyze_mental), ("timing", timing.analyze),
                           ("gdb", goals.analyze), ("gdb_equal_budget", extra.equal_budget)):
        result[name] = function()
        print("completed", name, flush=True)
    return result, resources(start, cpu)


def compact(obj):
    if isinstance(obj, float):
        return round(float(obj), 10)
    if isinstance(obj, list):
        return [compact(t) for t in obj]
    if isinstance(obj, dict):
        return {k: compact(v) for k, v in obj.items()}
    return obj


def compare(a, b, path="metrics"):
    if isinstance(a, dict):
        require(isinstance(b, dict) and set(a) == set(b), path + " fields differ")
        for k in a:
            compare(a[k], b[k], path + "." + k)
    elif isinstance(a, list):
        require(isinstance(b, list) and len(a) == len(b), path + " list differs")
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, path + "." + str(i))
    elif isinstance(a, float):
        require(isinstance(b, float) and math.isclose(a, b, abs_tol=1e-7, rel_tol=1e-7),
                path + " score differs")
    else:
        require(type(a) == type(b) and a == b, path + " differs")


def expected(task):
    """Keep the original counts. Require the complete source map of the scope rerun."""
    registration=json.loads((HERE/"scope_receipts.json").read_bytes())[task]
    path=HERE/(task+".json")
    raw=path.read_text(encoding="utf8").encode()
    require(hashlib.sha256(raw).hexdigest()==registration["baseline_sha256_lf"],
            "Historical result changed")
    reference=json.loads(raw)
    require(set(reference["sources_lf_utf8"])==set(registration["sources_lf_utf8"]),
            "Source inventory changed")
    reference["sources_lf_utf8"]=registration["sources_lf_utf8"]
    return reference


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true", help="Compare every aggregate and source against dev.json")
    cli.add_argument("--save", action="store_true", help="Save a new aggregate under the private cache only")
    args = cli.parse_args()
    result, env = compute()
    result = compact(result)
    serial = json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
    tag = hashlib.sha256(serial.encode()).hexdigest()
    if args.verify:
        compare(expected("dev"), result)
        print("verified all development aggregates and source fingerprints")
    if args.save:
        path = WORK / f"metrics-{tag[:12]}.json"
        require(path.resolve().parent == WORK.resolve() and not WORK.resolve().is_relative_to(ROOT),
                "Invalid metrics destination")
        if path.exists():
            require(path.read_bytes() == serial.encode(), "Conflicting file")
        else:
            with path.open("xb") as stream:
                stream.write(serial.encode())
        print("aggregate file", path.name)
    if not args.verify and not args.save:
        print(serial)
    print("aggregate SHA-256", tag)
    print("resources", json.dumps(env, sort_keys=True))


if __name__ == "__main__":
    main()
