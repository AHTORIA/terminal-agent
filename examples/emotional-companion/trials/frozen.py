"""Re-run the first two independent evidence comparisons from immutable Git trees."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

from suite import BASE, MEMORY, REPO, call

# Tree IDs stay identical when the same files are committed by a different Git client.
FIRST = {
    "holdout": ("d5a2d084bf3b7ff802b31640f4a89b54f777baa8", "frozen"),
    "stress": ("d49ba150f4c841138821a3de858cbc72efdd3e86", "second"),
}
RESULTS = REPO / "research_outputs" / "echo-continuity" / "results"


def export_core(ref: str, root: Path) -> Path:
    folder = root / ref
    archive = root / (ref + ".zip")
    subprocess.run(["git", "archive", "--format=zip", "-o", str(archive), ref,
                    "examples/emotional-companion/core"], cwd=REPO, check=True)
    with zipfile.ZipFile(archive) as source:
        source.extractall(folder)
    return folder / "examples/emotional-companion"


def verify(run: Path, folder: str) -> None:
    old = json.loads((RESULTS / folder / run.name).read_text(encoding="utf8"))
    new = json.loads(run.read_text(encoding="utf8"))
    for key in ("sha256", "data_sha256", "split", "ablate", "predictions", "metrics"):
        if old[key] != new[key]:
            raise ValueError(f"{run.name} differs from the archived run in {key}")
    print(run.name, "matched", new["metrics"]["exact_all"], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    dest = args.out.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        parser.error("Choose an empty destination to preserve earlier runs")
    with tempfile.TemporaryDirectory() as scratch:
        baseline = export_core(BASE, Path(scratch))
        for split, (tree, folder) in FIRST.items():
            candidate = export_core(tree, Path(scratch))
            runs = []
            for variant in ("base", "full", "history", "links", "scope"):
                run = dest / f"{split}-{variant}.json"
                source = baseline if variant == "base" else candidate
                flags = [] if variant in ("base", "full") else ["--ablate", variant]
                call(MEMORY / "replay.py", "--source", source, "--split", split,
                     "--output", run, *flags)
                runs.append(run)
            call(MEMORY / "audit.py", *runs)
            for run in runs:
                verify(run, folder)
    print("All ten runs match the original source digests and evidence predictions.")


if __name__ == "__main__":
    main()
