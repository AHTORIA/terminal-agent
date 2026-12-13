"""Run R26 counterexamples. Offline, temporary, synthetic. No user profiles or paid models."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = "02addf8d7a39db9129b6ebe87420524b33b6b40a"
PRIOR = "experiments/live_review"
SOURCE = ("app.py", "web_music.py", "web_profiles.py", "web_transcript.py", "profile_vault.py",
          "tests/test_web_profiles.py", "examples/emotional-companion/main.py",
          "examples/emotional-companion/core", PRIOR + "/fixtures.py")


def snapshot(root: Path):
    raw = subprocess.check_output(["git", "archive", "--format=zip", BASE, "--", *SOURCE], cwd=ROOT)
    with zipfile.ZipFile(io.BytesIO(raw)) as files:
        for entry in files.infolist():
            if entry.is_dir():
                continue
            target = root / entry.filename
            if target.suffix != ".py" or not target.resolve().is_relative_to(root.resolve()):
                raise ValueError(entry.filename)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as handle:
                handle.write(files.read(entry))


def digest(path: Path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def code(root: Path):
    paths = []
    for rel in SOURCE:
        path = root / rel
        paths.extend(path.glob("*.py") if path.is_dir() else [path])
    return {p.relative_to(root).as_posix(): digest(p) for p in sorted(paths)}


def offline(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        raise RuntimeError("Offline regression only")


def instrumentation():
    files = [*sorted(HERE.glob("*.py")), HERE / "legacy.json"]
    return {p.name:digest(p) for p in files}


def run(root, work, ui):
    hashes, probes = code(root), instrumentation()
    sys.path[:0] = [str(HERE), str(root / PRIOR), str(root / "examples/emotional-companion"),
                    str(root), str(root / "tests")]
    sys.addaudithook(offline)
    for k in ("LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING", "LANGSMITH_TRACING_V2",
              "STREAMLIT_BROWSER_GATHER_USAGE_STATS"):
        os.environ[k] = "false"
    from core import graph
    from observations import conduct
    if Path(graph.__file__).resolve() != (root / "examples/emotional-companion/core/graph.py").resolve():
        raise ValueError("Unexpected graph")
    observations = conduct(work, ui)
    if hashes != code(root) or probes != instrumentation():
        raise RuntimeError("Inputs changed during run")
    return dict(dataset="R26 synthetic development counterexamples and controls, chosen after review",
                model="rule-based scripts only, permissive critic, no remote endpoints",
                input_sha256_lf=hashes, ui=ui,
                probe_sha256_lf=probes,
                **observations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--archive", action="store_true", help="Use product snapshot " + BASE)
    source.add_argument("--checkout", type=Path, help="Equivalent trusted product checkout")
    parser.add_argument("--no-ui", action="store_true")
    parser.add_argument("--match", type=Path, help="Verify all observations and source digests")
    parser.add_argument("--prefix", type=Path,
                        help="Also require exact preservation of the earlier named traces and results")
    parser.add_argument("--strict", action="store_true", help="Fail on any behavioral gap")
    parser.add_argument("--out", type=Path, help="Write once to a new file")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="r26-simulated-") as tmp:
        work = Path(tmp)
        root = (args.checkout or ROOT).resolve()
        if args.archive:
            root = work / "baseline"
            snapshot(root)
        evidence = run(root, work, not args.no_ui)
    text = json.dumps(evidence, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    if args.match and json.loads(args.match.read_bytes()) != json.loads(text):
        raise SystemExit("Input, instrumentation or observation mismatch")
    if args.prefix:
        prior = json.loads(args.prefix.read_bytes())
        new = json.loads(text)
        for field in ("input_sha256_lf", "model", "dataset", "ui"):
            if prior[field] != new[field]:
                raise SystemExit("Prior and current input versions or scope differ")
        for field in ("worlds", "checks"):
            if not prior[field] or any(new[field].get(k) != row for k, row in prior[field].items()):
                raise SystemExit("Prior trace or observation changed")
        print("Preserved", len(prior["checks"]), "earlier checks and", len(prior["worlds"]), "histories")
    if args.out:
        with args.out.open("x", encoding="utf8", newline="\n") as handle:
            handle.write(text)
    checks = evidence["checks"]
    failures = [key for key, row in checks.items() if not row["ok"]]
    print(len(checks), "checks from", len(evidence["worlds"]), "synthetic histories")
    print(len(failures), "unmet expectations", *failures)
    if failures and args.strict:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
