"""R24 single-process registration, checkpointing and all-or-none scoring."""
from __future__ import annotations

from argparse import ArgumentParser
from datetime import datetime, timezone
from functools import partial
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import time_ns

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOCK = HERE / "registered.json"
WORLD = "experiments/consent_world/world.py"
BRANCH = "refs/remotes/origin/research/echo-evidence"
sys.path.insert(0, str(ROOT))
from experiments.consent_lit import inference, ledger
from experiments.consent_lit.ledger import encode, require
from experiments.consent_world import api


def checksummed(raw):
    return sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def plan():
    paths = [HERE / name for name in ("release.py", "inference.py", "ledger.py", "test_release.py",
                                       "expiry.py", "coupled.py", "test_expiry.py", "test_coupled.py")]
    paths.extend(ROOT / name for name in ("research/PRE_RELEASE_R24.md",
                 "examples/emotional-companion/core/source_flow.py", "experiments/consent/decision.py",
                 "experiments/consent_controls/policy.py", "experiments/consent_world/api.py",
                 "experiments/consent_world/PROTOCOL.md"))
    sources = {p.relative_to(ROOT).as_posix(): checksummed(p.read_bytes()) for p in paths}
    # Before release only the previously published hash is visible.
    public = (ROOT / "experiments/consent_world/PROTOCOL.md").read_text(encoding="utf8")
    world_hash, = re.findall(r"`world\.py` \| `([a-f0-9]{64})`", public)
    return dict(version=1, python="3.12.10", source=sources, world_sha256=world_hash,
                primary=inference.PRIMARY, bootstrap=inference.BOOT, signs=inference.DRAWS,
                **ledger.plan())


def canonical():
    return (json.dumps(plan(), indent=2, allow_nan=False, sort_keys=True) + "\n").encode("ascii")


def verify():
    registered = LOCK.read_bytes().replace(b"\r\n", b"\n")
    require(registered == canonical(), "Frozen protocol or files have changed")
    return sha256(registered).hexdigest()


def git(*args):
    return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=ROOT)


def confirm(commit, expected):
    """Called only for an explicit externally registered release."""
    require(re.fullmatch("[0-9a-f]{40}", commit), "Use the exact published Git commit")
    require(verify() == expected, "Wrong lock SHA-256")
    require(sys.version_info[:3] == (3, 12, 10) and sys.implementation.name == "cpython",
            "Use the registered CPython interpreter")
    git("merge-base", "--is-ancestor", commit, BRANCH)
    lock_path = LOCK.relative_to(ROOT).as_posix()
    require(checksummed(git("show", commit+":"+lock_path)) == expected, "Unregistered manifest")
    settings = plan()
    for name, sha in settings["source"].items():
        require(checksummed(git("show", commit+":"+name)) == sha, "Wrong Git source: " + name)
    # The generator is checked only after publication and all public preconditions.
    require(checksummed(git("show", commit+":"+WORLD)) == settings["world_sha256"]
            == checksummed((ROOT / WORLD).read_bytes()), "World differs from published protocol")


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write_once(path, raw):
    # Resume ignores incomplete files but never overwrites a completed job.
    tmp = path.with_suffix(path.suffix + ".partial-" + str(time_ns()))
    with tmp.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    require(not path.exists(), "Duplicate output")
    tmp.rename(path)


def prefix(directory):
    """Check each committed blob without opening its contents until all are ready."""
    paths = sorted(directory.glob("*.json.gz"))
    require(len(paths) <= len(list(ledger.jobs())), "Too many jobs")
    for i, path in enumerate(paths):
        expected = f"{i:03d}-" + sha256(path.read_bytes()).hexdigest() + ".json.gz"
        require(path.name == expected, "Corrupt, duplicated or unordered job")
    return paths


def score(paths, registration):
    jobs = list(ledger.jobs())
    require(len(paths) == len(jobs), "Need both complete groups before scoring")
    cohorts = {k: inference.Cohort(k, size) for k, size in ledger.SPLITS.items()}
    for expected, path in zip(jobs, paths, strict=True):
        raw = path.read_bytes()
        require(sha256(raw).hexdigest() == path.name[4:-8], "Changed job content")
        row = json.loads(gzip.decompress(raw))
        require((row["split"], row["arm"], row["seed"]) == expected
                and row["registration"] == registration, "Unexpected job")
        cohorts[expected[0]].consume(row, len(raw))
    return dict(registration=registration, receipts=[p.name for p in paths],
                result=inference.conclude(cohorts))


def execute(args):
    require(args.registered and args.commit and args.digest and args.out,
            "Require --registered --commit SHA --digest SHA256 --out DIRECTORY")
    confirm(args.commit, args.digest)
    identity = dict(commit=args.commit, digest=args.digest)
    out = args.out.resolve()
    receipt = out / "started.json"
    report = out / "summary.json"
    if args.command == "launch":
        out.mkdir(parents=True, exist_ok=False)
        write_once(receipt, encode(dict(registration=identity, time=stamp(), python=sys.version)))
    require(json.loads(receipt.read_bytes())["registration"] == identity, "Wrong release receipt")
    paths = prefix(out)
    jobs = list(ledger.jobs())
    if args.command != "summarize":
        require(not report.exists(), "Already completed. Use summarize to verify.")
        for i in range(len(paths), len(jobs)):
            group, arm, seed = jobs[i]
            require(verify() == args.digest, "Changed inputs during collection")
            started = stamp()
            # Preserve every attempt. Only fully saved jobs are ever resumed.
            with (out / "attempts.jsonl").open("ab") as log:
                log.write(encode([started, i, group, arm, seed]) + b"\n")
            play = partial(api.run, group, preregistered=True)
            data = ledger.collect(play, arm, seed, ledger.SPLITS[group])
            data.update(registration=identity, split=group, start=started, end=stamp())
            raw = gzip.compress(encode(data), compresslevel=3, mtime=0)
            write_once(out / (f"{i:03d}-" + sha256(raw).hexdigest() + ".json.gz"), raw)
            print(f"{i+1}/{len(jobs)} {group} {arm} {seed} saved", flush=True)
        confirm(args.commit, args.digest)
        paths = prefix(out)
    result = encode(score(paths, identity)) + b"\n"
    if args.command != "summarize":
        write_once(report, result)
    require(report.read_bytes() == result, "Summary verification failure")
    print("Verified", report.name, sha256(result).hexdigest())


def dev():
    """Small serial check against public development data, no files written."""
    common = None
    for arm in ("product0", "r24x_ids", "ridge_coin"):
        row = ledger.collect(partial(api.run, "dev"), arm, 2026, (64, 128))
        users = row["people"]
        shared = [ledger.digest(p["shared"]) for p in users]
        require(common is None or common == shared, "Changed public inputs")
        common = shared
        scores = [inference.metrics(p, arm, "dev") for p in users]
        print("Verified dev", arm, len(scores), len(scores[0]))
        if arm == "product0":
            mean = sum(r[arm]["loss"] for r in scores)/64
            require(abs(mean - .065601) < .00000051, "Dev candidate anchor mismatch")
        if arm == "ridge_coin":
            for name, counts in (("static", (88, 57)), ("medium", (48, 22))):
                truths = [(claim, state[-1]) for p in users for state, claim in
                          zip(p["shared"], p["expiry"][name]) if claim is not None]
                require((len(truths), sum(a != b for a, b in truths)) == counts, "Expiry drift")


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("prepare", "verify", "dev", "launch", "resume", "summarize"))
    cli.add_argument("--registered", action="store_true")
    cli.add_argument("--commit")
    cli.add_argument("--digest")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    require(sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode and __debug__,
            "Run with python -I -B -S and assertions enabled")
    if args.command in ("prepare", "verify", "dev"):
        if args.command == "prepare":
            with LOCK.open("xb") as f:
                f.write(canonical())
        print("Manifest", verify(), "jobs", len(list(ledger.jobs())))
        if args.command == "dev":
            dev()
    else:
        execute(args)


if __name__ == "__main__":
    main()
