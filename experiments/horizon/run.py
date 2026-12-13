"""Orchestrate frozen R11 inputs, actions, and optional completed local-reader scoring."""
from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys

from source import HERE, corpus, encode, ensure_private, gate, index, load, parser, require, sha, verified

ROOT = HERE.parents[1]
DEFAULT = ROOT / "results" / "r11"


def verify_sources():
    proof = load(HERE / "frozen.json")
    for rel, value in proof["files"].items():
        file = (ROOT / rel).resolve()
        require(file.is_relative_to(ROOT) and sha(file.read_text(encoding="utf8")) == value,
                "Changed frozen source: " + rel)
    return proof


def verify_aggregates(where, proof):
    for name, digest in proof["dev"].items():
        file = where / name
        require(sha(encode(load(file))) == digest, "Reproduced development aggregate differs: " + name)
    return len(proof["dev"])


def check(args, proof):
    # Development-only validation: fixed binaries/files, metadata and frozen checksums; no answer reads.
    require(args.split == "dev", "Preflight uses only the unsealed development partition")
    verified(args.data, "horizon/evaluate.py")
    count = verify_aggregates(args.results, proof)
    assigned = index(args.data, "dev", False)
    print("frozen files", len(proof["files"]), "aggregates", count, "dev actors", assigned["people"],
          "dev questions", assigned["n"], "membership", assigned["membership"], flush=True)
    folder = args.work / "dev"
    if (folder / "source.json").exists():
        rows = corpus(args.work, "dev", False)
        require(load(folder/"index.json") == assigned, "Local roster changed")
        require(sha(encode(rows)) == proof["projection"], "Local development inputs changed")
        if (folder / "all.json").exists():
            from plan import collect
            proposals = collect(args.work, rows, "dev")
            require(sha(encode(proposals)) == proof["forecasts"], "Local development predictions changed")
            print("cached development predictions", len(proposals), "verified", flush=True)


def launch(args, name, *options):
    command = [sys.executable,"-B",str(HERE/name),"--data",str(args.data),"--work",str(args.work),
               "--split",args.split]
    if args.release_holdout:
        command.append("--release-holdout")
    print("step", name, args.split, flush=True)
    subprocess.run(command + [str(x) for x in options], check=True)


def dispatch(args):
    gate(args.split, args.release_holdout)
    ensure_private(args.work)
    proof = verify_sources()
    if args.reader:
        require(args.tag and re.fullmatch(r"[A-Za-z0-9_-]+", args.tag), "Specify --tag, e.g. q4")
        require(args.reader.resolve().is_relative_to((args.work/args.split).resolve()),
                "Reader outputs must be private")
        out = args.results / f"{args.split}-reader-{args.tag}.json"
        other = args.results / f"{args.split}-reader-{args.tag}-length.json"
        launch(args,"score.py","--reader",args.reader,"--out",out)
        launch(args,"shortcut.py","--reader",args.reader,"--baseline",out,"--out",other)
        print("reader aggregate digests", sha(encode(load(out))), sha(encode(load(other))))
        return
    require(not args.tag, "--tag is only for --reader")
    if args.trial:
        launch(args, "local_reader.py", "--dry-run")
        return
    if not args.actions:
        check(args,proof)
        return
    if args.split == "holdout":
        verify_aggregates(DEFAULT, proof)
    folder = args.results
    baseline = folder / f"{args.split}-actions.json"
    launch(args, "source.py", *([] if args.arrow else ["--low-memory"]))
    launch(args, "projection.py", "--out", folder / f"{args.split}-structure.json")
    launch(args, "plan.py")
    launch(args, "shift.py")
    launch(args, "score.py", "--out", baseline)
    launch(args, "shortcut.py", "--baseline", baseline, "--out", folder / f"{args.split}-length.json")
    launch(args, "shift.py", "--out", folder / f"{args.split}-shift.json")
    if args.split == "dev":
        verify_aggregates(folder, proof)
    print(args.split, "completed", flush=True)


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--results", type=Path, default=DEFAULT)
    cli.add_argument("--tag")
    cli.add_argument("--arrow", action="store_true", help="Native Arrow path on high-memory hosts")
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--actions", action="store_true", help="Build and score all frozen CPU comparisons")
    modes.add_argument("--reader", type=Path, help="Score a completed private trial, without launching a model")
    modes.add_argument("--trial", action="store_true", help="Dry-run only, with no server or model loading")
    modes.add_argument("--check", action="store_true", help="Check frozen local inputs and metrics (default)")
    dispatch(cli.parse_args())
