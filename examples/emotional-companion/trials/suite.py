"""Run baseline, candidate and offline ablations with one interpreter and the same data."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

BASE = "c4607432303856a2151de308ce9e58de23011665"
HERE = Path(__file__).resolve().parent
CODE = HERE.parent
REPO = CODE.parents[1]
MEMORY = CODE / "benchmarks" / "memory"


def call(script, *arguments):
    subprocess.run([sys.executable, str(script), *map(str, arguments)], check=True, cwd=REPO)


def compare(base, destination, splits, scale):
    for split in splits:
        paths = []
        for variant in ("base", "full", "history", "links", "scope"):
            args = ["--source", base] if variant == "base" else []
            if variant not in ("base", "full"):
                args.extend(["--ablate", variant])
            elif scale and split == splits[0]:
                args.extend(["--scale", *scale])
            path = destination / f"{split}-{variant}.json"
            call(MEMORY / "replay.py", "--split", split, "--output", path, *args)
            paths.append(path)
        call(MEMORY / "audit.py", *paths)
    for variant, flags in (("base", ["--source", base]), ("full", []), ("boundaries", ["--ablate", "boundaries"])):
        call(HERE / "dialogue.py", "--out", destination / f"dialogue-{variant}.json", *flags)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="Companion module from a separate checkout of c460743")
    parser.add_argument("--split", choices=["dev", "holdout", "both", "stress", "all"], default="dev")
    parser.add_argument("--scale", type=int, nargs="*", default=[32, 256])
    args = parser.parse_args()
    dest = args.out.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        parser.error("Use an empty output folder to preserve earlier runs")
    splits = ["dev", "holdout"] if args.split == "both" else [args.split]
    if args.split == "all":
        splits = ["dev", "holdout", "stress"]
    with tempfile.TemporaryDirectory() as scratch:
        base = args.baseline
        if not base:
            archive = Path(scratch) / "baseline.zip"
            subprocess.run(["git", "archive", "--format=zip", "-o", str(archive), BASE,
                            "examples/emotional-companion/core"], cwd=REPO, check=True)
            with zipfile.ZipFile(archive) as z:
                z.extractall(scratch)
            base = Path(scratch) / "examples/emotional-companion"
        compare(base.resolve(), dest, splits, args.scale)
    print("Summary")
    for path in sorted(dest.glob("*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        print(path.stem, ([sum(r["passed"] for r in result), len(result)] if isinstance(result, list)
                          else result["metrics"]["exact_all"]))


if __name__ == "__main__":
    main()
