"""Run development counterexamples offline. Temporary profiles only, no stored user data."""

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
BASE = "af45e39d7c8d536e21af4ee8ad85cd0b3f6932c2"
SOURCE = ("app.py", "web_music.py", "web_profiles.py", "web_transcript.py", "profile_vault.py",
          "tests/test_web_profiles.py", "examples/emotional-companion/main.py", "examples/emotional-companion/core")


def snapshot(root: Path):
    raw = subprocess.check_output(["git", "archive", "--format=zip", BASE, "--", *SOURCE], cwd=ROOT)
    with zipfile.ZipFile(io.BytesIO(raw)) as files:
        for item in files.infolist():
            if item.is_dir():
                continue
            path = root / item.filename
            if not (path.resolve().is_relative_to(root.resolve()) and path.suffix == ".py"):
                raise ValueError(item.filename)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(files.read(item))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def code(root: Path):
    paths = []
    for rel in SOURCE:
        path = root / rel
        paths.extend(path.glob("*.py") if path.is_dir() else [path])
    return {k.relative_to(root).as_posix(): digest(k) for k in sorted(paths)}


def offline(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        raise RuntimeError("Network access disabled for synthetic development probes")


def run(root, work, ui):
    before = code(root)
    sys.path[:0] = [str(HERE), str(root / "examples/emotional-companion"), str(root), str(root / "tests")]
    sys.addaudithook(offline)
    for k in ("LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING", "LANGSMITH_TRACING_V2",
              "STREAMLIT_BROWSER_GATHER_USAGE_STATS"):
        os.environ[k] = "false"
    from checks import run_checks
    from core import graph
    if Path(graph.__file__).resolve() != (root / "examples/emotional-companion/core/graph.py").resolve():
        raise ValueError("Unexpected graph import")
    outcomes = run_checks(work, ui)
    if code(root) != before:
        raise RuntimeError("Source changed during the probe. Repeat on a stable checkout.")
    return {
        "data": "synthetic, authored after code review, development only",
        "model": "scripted, approves every draft by design",
        "ui": ui,
        "input_files_sha256_lf": before,
        "probe_sha256_lf": {p.name: digest(p) for p in sorted(HERE.glob("*.py"))},
        "checks": outcomes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--archive", action="store_true", help="Use original local commit " + BASE)
    src.add_argument("--checkout", type=Path, help="Use this trusted source tree instead of the working tree")
    parser.add_argument("--no-ui", action="store_true", help="Skip only test profile and browser observations")
    parser.add_argument("--strict", action="store_true", help="Fail on any unmet expectation")
    parser.add_argument("--match", type=Path, help="Check all source hashes, observations and expectations")
    parser.add_argument("--out", type=Path, help="Exclusive write of local observations")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="echo-owner-review-") as base:
        work = Path(base)
        root = (args.checkout or ROOT).resolve()
        if args.archive:
            root = work / "archive"
            snapshot(root)
        report = run(root, work, not args.no_ui)
    text = json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    if args.match and json.loads(args.match.read_bytes()) != json.loads(text):
        raise SystemExit("Source, instrumentation or observation changed")
    if args.out:
        with args.out.open("x", encoding="utf8", newline="\n") as handle:
            handle.write(text)
    rows = report["checks"]
    for label, value in rows.items():
        print(label, "ok" if value["ok"] else "counterexample")
    failures = [key for key, row in rows.items() if not row["ok"]]
    print(len(rows), "checks,", len(failures), "unmet expectations")
    if args.strict and failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
