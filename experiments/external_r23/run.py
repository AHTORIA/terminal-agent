"""Run the two offline R23 diagnostics. Install nothing, use no model."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    sys.dont_write_bytecode = True
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"

import audit
import candidate
import null_check
import order
import sources

SUMMARY = HERE / "summary.json"
LOCKED = ("run.py", "sources.py", "candidate.py", "order.py", "audit.py", "null_check.py",
          "PROTOCOL.md", "FOLLOWUP.md", "freeze.json")


def clean(x):
    if isinstance(x, float):
        return round(x, 10)
    if isinstance(x, list):
        return [clean(i) for i in x]
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    return x


def score(path, types, tables):
    valid, eligible, counts = candidate.project(candidate.rows(path))
    primary_a = candidate.analyze(valid, eligible, counts)
    primary_b = order.analyze(types, tables)
    extra_a = audit.report(path, eligible)
    extra_b = null_check.verify_input(types, tables, primary_b)
    if extra_a:
        exact = extra_a["reconnect"]["all"]
        direct = primary_a["continuation"]["counts"]
        sources.require(exact["direct"] == direct["connected"]
                        and exact["direct_top"] == direct["chosen_top"],
                        "Direct and hashed matches disagree")
    return clean({"A": primary_a, "B": primary_b, "followup_A": extra_a, "followup_B": extra_b,
                  "sha256_lf": {name: sources.digest(HERE / name) for name in LOCKED}})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=sources.DEFAULT_CACHE)
    cli.add_argument("--tutor-cache", type=Path,
                     help="Optional existing R18 dev cache, strictly read-only")
    action = cli.add_mutually_exclusive_group()
    action.add_argument("--fetch", action="store_true", help="Fetch and validate fixed dev inputs only")
    action.add_argument("--verify", action="store_true", help="Run offline against checked-in summary")
    action.add_argument("--save", action="store_true", help="First release only; never overwrite")
    args = cli.parse_args()
    svg = sources.svg(args.cache, fetch=args.fetch)
    folder = args.tutor_cache if args.tutor_cache is not None else args.cache
    types, tables = sources.tutor(folder, fetch=args.fetch and args.tutor_cache is None)
    if args.fetch:
        print("Verified DiscoverLLM SVG train and TutorDuel L/J dev.")
        return
    result = score(svg, types, tables)
    text = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.save:
        with SUMMARY.open("x", encoding="utf-8", newline="\n") as out:
            out.write(text)
    if args.verify or args.save:
        sources.require(SUMMARY.read_text("utf-8") == text, "Summary mismatch")
        print("Verified aggregate (LF, 10 decimals):", sources.sha(text.encode()))
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
