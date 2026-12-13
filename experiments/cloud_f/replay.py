"""Review-only, CPU-only CF-01/02 replay. Never imports the host application."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from integrity import CLOUD_CSV, emit, encode, offline, prepare, require, sha
from recount import SPLITS, check_seeds, recount, secondary, summary


def dispatch(script, *args):
    old = sys.argv
    output = StringIO()
    try:
        sys.argv = [script + ".py", *map(str, args)]
        with redirect_stdout(output):
            try:
                runpy.run_path(sys.argv[0], run_name="__main__")
            except SystemExit as exc:
                require(script == "test_policy" and exc.code in (None, 0), "Cloud tests failed")
    finally:
        sys.argv = old
    return output.getvalue().encode("utf8")


def execute(work):
    folder = prepare(work)
    data, reports = work / "data", work / "traces"
    os.chdir(folder)
    sys.path.insert(0, str(folder))
    require(dispatch("world", data) == Path("DATA.lock").read_bytes(), "Synthetic data drift")
    dispatch("test_policy")
    checks = json.loads(dispatch("audit"))
    grid = json.loads(dispatch("scope_grid"))
    dispatch("score", data, reports, *SPLITS)
    cf02 = json.loads(dispatch("second"))
    diagnostics = json.loads(dispatch("diagnose", data, reports))
    records = {key: json.loads((reports / (key + ".json")).read_bytes()) for key in SPLITS}
    csv_bytes = summary(records)
    require(sha(csv_bytes) == CLOUD_CSV, "Summary differs from cloud manifest")
    print("Cloud summary matched", sha(csv_bytes), flush=True)
    actor_ids = set()
    primary = {key: recount(data / (key + ".jsonl"), reports / (key + ".csv"), records[key], actor_ids)
               for key in SPLITS}
    posthoc = secondary(cf02)
    require(len(actor_ids) == 464, "Duplicated trajectory")
    frozen = dict(factorial=checks, grid=grid, cf02=cf02,
                  disagreement={name: result["counts"] for name, result in diagnostics.items()})
    review = dict(primary=primary, exact_ask_budget=posthoc, disjoint_seeds=check_seeds(),
                  unique_cf01_trajectories=len(actor_ids))
    return {"summary.csv": csv_bytes, "cloud.json": encode(frozen), "audit.json": encode(review)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Fresh directory for aggregate results")
    args = parser.parse_args()
    require(sys.flags.isolated and sys.flags.no_site and not sys.flags.optimize,
            "Run in a fresh process using python -I -B -S, without -O")
    require(sys.version_info[:2] == (3, 12) and sys.implementation.name == "cpython",
            "This replay checks exact CPython 3.12 floating-point serialization")
    out = args.out.resolve()
    require(not out.exists(), "Use a fresh output directory")
    start = perf_counter()
    home = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="cf-") as tmp:
        root = Path(tmp).resolve()
        offline((root, out))
        try:
            artifacts = execute(root)
        finally:
            os.chdir(home)
    out.mkdir(parents=True)
    for name, payload in artifacts.items():
        emit(out / name, payload)
        print(name, len(payload), sha(payload))
    print("Elapsed seconds", round(perf_counter() - start, 3))


if __name__ == "__main__":
    main()
