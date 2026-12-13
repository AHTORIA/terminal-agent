"""Offline R08 verification, resumable generation and separate scoring. Only 'run' loads a model."""
from __future__ import annotations

import argparse
from collections import Counter
import contextlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent)]
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import locomo_reader as reader
from receipts import Journal, require, writer

PLAN = "88c784002e541ab54964df1832d3b67e37f0b430d1ac94e3e7e5f23d8fb4edfb"
CODE = {
    "locomo_qa_score.py": "bb74c1658d76b25cfa1970512a774c3b61d9e5aca279afaf42a1e87ef1797a40",
    "paired.py": "5e575a4e76cb4e6bb3b91c8547127f700d4aeae89b943df9990ef016752cbdb3",
    "protocol_metrics.py": "c02a45d399a50a97cdac9db67a20691b7a0638b7106286ddea0c6c0fb07cf398",
    "reference_audit.py": "ad0eb9635c8230141d7344d1662d8385fa0b42d6c21f135cd9b9eaff1c402280",
    "fetch_public.py": "09d6ae42a84ab636dd7a05a62a727ef9895d64947328a05d1f6ef1441f4a187e",
}
PROFILES = {"primary": "r01-base-s", "transfer": "r01-base-b"}
SUMMARIES = {
    "r01-base-s": "8bd289ebbf8d36476a9165b8fa997c12fde2465520672de1e6705128bff1d69a",
    "r01-base-b": "32b1a2b3a1f7fb0ae572d62154fbf185a2adde78b1934fe0c1826ec7c8ed9b7a",
    "r03-dense-locomo": "bf5e49b61fc2cb86dc4969f732cb4ec4d133feac63ab7d900fb90fa5104d7688",
    "r04-locomo": "80cc29db7f8e61f20f888cb16b59ab9a0a02d0ef783049d0e3725a5c8afb81bc",
}


def offline(event, args):
    if event in ("socket.connect", "socket.bind", "socket.getaddrinfo", "subprocess.Popen", "os.system"):
        raise PermissionError("No connections or subprocesses in offline R08 checks")


def match(path, expected):
    require(reader.file_sha(path) == expected, f"Changed file {path.name}")


def summary(name):
    path = REPO / "results" / name / "summary.json"
    match(path, SUMMARIES[name])
    return reader.read(path)


def prepare(data, runs):
    for filename, expected in CODE.items():
        match(HERE.parent / filename, expected)
    dense = summary("r03-dense-locomo")
    pairs = summary("r04-locomo")
    for name, pin in dense["hashes"].items():
        match(runs / "r03-dense-locomo" / name, pin)
    match(runs / "r04-locomo/scored/predictions.json", pairs["pred_sha"])
    plan, links, tasks = reader.schedule(runs, data, reader.DEFAULT)
    require(reader.digest(plan) == PLAN, "Frozen sources or prompt schedule changed")
    import locomo_qa_score as scoring
    scoring.official(data / "reference")
    deps = {pkg: version(pkg) for pkg in ("httpx", "numpy", "scipy", "nltk", "rank-bm25", "regex", "ijson")}
    from independent import coverage, targets, constants
    truth = targets(data)
    sizes = [len(p.encode()) for _, p in tasks]
    n = len(tasks)
    print(json.dumps(dict(plan=plan, packages=deps, python=sys.version.split()[0],
                          unique_bytes=sum(sizes), max_bytes=max(sizes),
                          multiplicity=Counter(Counter(x.message for x in links).values()),
                          per_reader=dict(parts=(n+reader.PART-1)//reader.PART, requests=n,
                                          input_acceptance_limit=n*11999, output_limit=n*32),
                          coverage=coverage(truth, links),
                          controls=constants(data, truth, links),
                          cached_work=dict(r03_mini_extra_pairs=len(truth)*dense["settings"]["width"],
                                           r04_panel_examples=pairs["run"]["meta"]["inferences"])),
                     allow_nan=False), flush=True)
    return plan, links, tasks


def identity(profile, plan, server, model):
    original = summary(PROFILES[profile])["inputs"]["config"]
    if model is not None:
        match(model, original["model"])
        match(server, original["server"])
    return dict(plan, model=original["model"], server=original["server"], smoke=False, batch=reader.PART)


def score(data, runs, log, links):
    """Use the frozen scorer and separately reconstruct the primary endpoints."""
    import locomo_qa_score as native
    from independent import audit
    state = log.status()
    require(state["complete"], "Scoring requires a complete reader")
    out = log.folder / "scores"
    if not out.exists():
        # A crash in scoring must not trigger another generation or replace old evidence.
        import tempfile
        with tempfile.TemporaryDirectory(dir=log.folder) as tmp:
            stage = Path(tmp) / "scores"
            argv = ["locomo_qa_score.py", "--data", str(data), "--runs", str(runs),
                    "--source", str(log.source), "--out", str(stage)]
            with patch.object(sys, "argv", argv):
                native.main()
            stage.rename(out)
    report = reader.read(out / "summary.json")
    require(report["config"] == log.config and report["scoring"] == CODE["locomo_qa_score.py"]
            and report["observed"]["complete_receipt"] == reader.file_sha(log.source / "complete.json"),
            "Score provenance differs from the run")
    verified = audit(data, links, log.rows, reader.read(out / "numeric.json"), report)
    result = dict(verified, run=state, summary_sha=reader.file_sha(out / "summary.json"))
    path = out / "review.json"
    if path.is_file():
        require(reader.read(path) == result, "Independent review changed")
    else:
        reader.save(path, result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["check", "run", "status", "score", "exercise"])
    p.add_argument("--phase", required=True, type=Path, help="Private directory containing public/ and runs/")
    p.add_argument("--root", type=Path, help="Private output directory, default PHASE/runs/r08")
    p.add_argument("--primary", type=Path)
    p.add_argument("--transfer", type=Path)
    p.add_argument("--server", type=Path)
    p.add_argument("--profile", choices=[*PROFILES, "both"], default="both")
    p.add_argument("--retry-id", help="Explicitly replay a single unresolved request in one profile")
    args = p.parse_args()
    if args.mode != "run":
        sys.addaudithook(offline)
    profiles = list(PROFILES) if args.profile == "both" else [args.profile]
    if args.retry_id and (args.mode != "run" or len(profiles) != 1):
        p.error("Use --retry-id with run and exactly one profile")
    paths = [getattr(args, k) for k in profiles] + [args.server]
    if (args.mode == "run" or any(paths)) and not all(paths):
        p.error("Provide --server and a model path for each selected profile")
    phase = args.phase.resolve()
    runs, data = phase / "runs", phase / "public"
    root = (args.root or runs / "r08").resolve()
    require(not root.is_relative_to(REPO), "Keep private runs outside this repository")
    plan, links, tasks = prepare(data, runs)
    configs = {k: identity(k, plan, args.server, getattr(args, k)) for k in profiles}
    print(json.dumps(dict(profiles=profiles, binary_digests_verified=all(paths))), flush=True)
    if args.mode == "check":
        return
    if args.mode == "exercise":
        from independent import exercise
        exercise(data, links, tasks)
        return
    guard = writer(root) if args.mode in {"run", "score"} else contextlib.nullcontext()
    with guard:
        for name in profiles:
            log = Journal(reader, root / name, configs[name], tasks)
            if args.mode == "run":
                reader.disable_external()
                args.model = getattr(args, name)
                log.run(plan, args, args.retry_id)
            info = score(data, runs, log, links) if args.mode == "score" else log.status()
            print(json.dumps({name: info}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
