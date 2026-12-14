"""Prospective R36 R1 recovery. The original evidence is always read-only."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ORIGINAL = dict(head="d8d8bec2fa062cb15433575dea0b70fb41e0a426",
                pin="1161d020afaf2ea2e654e289e124c8a689bc48e0c03b37117930bb58c9a47a21",
                proof="cfade4f9d02626cc15180dd079ddb85f0d5b6af3808e008620ca0c28b2cbb66d")
LOCK = HERE / "registration.json"
FILES = {"started.json", "completed.json", "reference.json", "journal.jsonl", "sidecar.jsonl"}
SEALED = {"q4", "predictions.json", "proof.json"}
os.environ["GIT_OPTIONAL_LOCKS"] = "0"  # Keep even the original status checks read-only.


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root).decode("utf-8").strip()


def clean_tree(root, receipt):
    if (not re.fullmatch("[0-9a-f]{40}", receipt or "")
            or Path(git(root, "rev-parse", "--show-toplevel")).resolve(strict=True) != root
            or git(root, "rev-parse", "HEAD") != receipt or git(root, "status", "--porcelain")):
        raise ValueError(f"Need a clean checkout at the specified commit in {root}")


def original_tree(raw):
    if not raw:
        raise ValueError("Set ECHO_R36_ORIGINAL_TREE to the separate original R36 checkout")
    root = Path(raw).resolve(strict=True)
    if root == ROOT or ROOT in root.parents or root in ROOT.parents:
        raise ValueError("Use two separate checkouts for R36 and R1")
    clean_tree(root, ORIGINAL["head"])
    return root


# Authenticate the old checkout before importing its code. The old study adds
# only its own design, experiments, product and repository paths to sys.path.
FROZEN = original_tree(os.environ.get("ECHO_R36_ORIGINAL_TREE"))
sys.path.insert(0, str(FROZEN/"experiments/episode_design"))
import study as base
from study import api, q, read, require, write_new
import compare
sys.path.insert(0, str(HERE))
import transport
sys.path.pop(0)


def check_origins():
    require(base.ROOT == FROZEN and base.LOCK == FROZEN/"experiments/episode_design/registration.json",
            "Original study is not bound to the old checkout")
    require(Path(transport.__file__).resolve() == HERE/"transport.py" and transport.q is q,
            "Wrong R1 repair module")
    for name in ("study", "proposals", "rankings", "selection", "compare", "local_endpoint",
                 "encoders", "fetch_encoders", "episode_challenger.rival", "core.episode_choice",
                 "core.episode_encoder", "core.episode_book", "benchmarks.episode_choices.api"):
        require(FROZEN in Path(sys.modules[name].__file__).resolve().parents,
                f"Original dependency loaded outside the frozen checkout: {name}")


def registration():
    check_origins()
    transport.check_repair()
    frozen = read(base.LOCK)
    require(api.digest(frozen) == ORIGINAL["pin"], "Wrong R36 registration")
    files = [*HERE.glob("*.py"), ROOT/"research/PRE_RELEASE_R36_REBUILD.md"]
    code = {p.relative_to(ROOT).as_posix():
            sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in sorted(files)}
    old_lock = {base.LOCK.relative_to(FROZEN).as_posix():
                sha256(base.LOCK.read_bytes().replace(b"\r\n", b"\n")).hexdigest()}
    return dict(study="R36-selection-v1-R1", original=ORIGINAL, original_lock=old_lock, code=code,
                unchanged={k:v for k,v in frozen.items() if k not in ("study", "code")},
                repair="Panel.ask response buffer wire -> reply_bytes",
                retained="all original CPU rows", fresh="all four Q4 reads per observation")


def authorize(args):
    lock = registration()
    require(api.encode(lock) == api.encode(read(LOCK)), "Changed R1 registration")
    pin = api.digest(lock)
    if args.split == "test":
        require(args.preregistered and args.pin == pin and args.receipt != ORIGINAL["head"],
                "Verify the published R1 plan, its new commit and the original receipt first")
    base.clean_tree(ORIGINAL["head"])  # This is bound to base.ROOT, checked by check_origins.
    if args.command != "pin" or args.split == "test":
        require(args.receipt != ORIGINAL["head"], "Use a distinct R1 commit")
        clean_tree(ROOT, args.receipt)
    require(api.encode(base.registration()) == api.encode(read(base.LOCK)),
            "Original R36 code, benchmark, environment or model configuration changed")
    return pin


def exact(folder, names):
    require({p.name for p in folder.iterdir()} == names, "Incomplete or unexpected evidence files")
    require(all((folder/k).resolve(strict=True) == folder/k for k in names),
            "Evidence must be regular files and directories, without redirection")


def same(path, expected):
    require(path.read_bytes() == api.encode(expected)+b"\n", f"Changed {path.name}")


def records(folder):
    with (folder/"sidecar.jsonl").open("rb") as stream:
        for line in stream:
            yield json.loads(line)


def original(folder, split):
    """Close the old manifest and replay its two panels before taking only its CPU rows."""
    exact(folder, SEALED | {"cpu"})
    for name in ("cpu", "q4"):
        exact(folder/name, FILES)
    formal = split == "test"
    pin = ORIGINAL["pin"] if formal else "development-only"
    head = ORIGINAL["head"] if formal else "dev"
    if formal:
        require(api.digest(read(folder/"proof.json")) == ORIGINAL["proof"], "Wrong original proof")
    old, proof = base.merged(folder, split, pin)
    same(folder/"proof.json", proof)
    same(folder/"predictions.json", old)
    require(proof["cpu"]["head"] == proof["q4"]["head"] == head, "Wrong old commit")
    if formal:
        require(len(old) == 259 and api.digest(proof) == ORIGINAL["proof"], "Unbound old evidence")
    for row in records(folder/"q4"):
        require(row["trace"] == {"error":"UnboundLocalError"}
                and all(pred == api.normalize(None, row["n"]) for pred in row["predictions"].values()),
                "Old Q4 did not fail uniformly before transport")
    cpu = [dict(obs_sha256=r["obs_sha256"],
                predictions={k:r["predictions"][k] for k in base.PANEL["cpu"]}) for r in old]
    require(api.digest(cpu) == proof["cpu"]["predictions"], "CPU rows changed")
    failure = dict(head=head, pin=pin, proof=api.digest(proof), predictions=proof["predictions"],
                   q4=proof["q4"], error="UnboundLocalError", affected=len(old), requests=0)
    return cpu, proof["cpu"], failure


def q4(root, split, pin, head):
    folder = root/"q4"
    exact(folder, FILES)
    rows, summary = base.validate_panel(folder, split, "q4", pin)
    require(summary["head"] == head, "Wrong R1 commit")
    usage = transport.audit(records(folder))
    require(usage["records"] == 4*len(rows), "Incomplete request ledger")
    return rows, summary, usage


def merged(retained, fresh, split, pin):
    cpu, a, failure = retained
    new, b, usage = fresh
    rows = []
    for x, y in zip(cpu, new, strict=True):
        require(x["obs_sha256"] == y["obs_sha256"], "Unpaired panels")
        require(not (x["predictions"].keys() & y["predictions"].keys()), "Overlapping arms")
        rows.append(dict(obs_sha256=x["obs_sha256"], predictions=x["predictions"] | y["predictions"]))
    verified = api.verify(split, rows, preregistered=split=="test")
    proof = dict(study=pin, split=split, original=failure, cpu=a, q4=b, transport=usage,
                 verification=verified, predictions=api.digest(rows))
    return rows, proof


def capture(args, root, pin, head):
    if root.exists():
        exact(root, set())
    base.check_assets(args, "q4")
    with base.serve(args.server, args.q4, seed=q.SEED, ctx=q.CONTEXT, threads=6) as (address, key, _):
        engine = transport.Panel(address, key)
        folder = root/"q4"
        folder.mkdir(parents=True)  # Exclusive creation before the first observation.
        base.capture_panel(folder, args.split, "q4", engine, plan=pin, receipt=head)
    require(authorize(args) == pin, "Changed registration during capture")
    _, summary, usage = q4(root, args.split, pin, head)
    print("Q4", api.digest(summary), api.encode(usage).decode())


def attest_or_score(args, root, rows, proof):
    require(args.proof == api.digest(proof), "Independently verify the published R1 proof first")
    same(root/"proof.json", proof)
    same(root/"predictions.json", rows)
    opening = root/"opened.json"
    if args.command in ("attest", "release"):
        exact(root, SEALED)
        if args.command == "attest":
            print("Verified unopened proof", args.proof)
            return
        write_new(opening, dict(utc=base.utc(), proof=args.proof))
    else:
        require(args.command == "check" and read(opening)["proof"] == args.proof, "Wrong release")
        require(all((root/f).is_file() for f in ("grades.json", "contrasts.json")),
                "Incomplete release. Preserve it and do not reopen")
    report = api.grade(args.split, rows, preregistered=args.split=="test")
    results = compare.analyze(report)
    for name, data in (("grades", report), ("contrasts", results)):
        path = root/(name+".json")
        if args.command == "release":
            write_new(path, data)
        same(path, data)
        print(name, api.digest(data))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("command", choices=("pin", "preflight", "capture", "verify", "attest", "release", "check"))
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    for key in ("original", "root", "server", "q4"):
        p.add_argument("--"+key, type=Path)
    for key in ("pin", "receipt", "proof"):
        p.add_argument("--"+key)
    p.add_argument("--preregistered", action="store_true")
    args = p.parse_args(argv)
    base.disable_external()
    cmd = args.command
    if args.split == "dev" and cmd != "pin" and args.receipt is None:
        args.receipt = git(ROOT, "rev-parse", "HEAD")
    pin = authorize(args)
    if cmd == "pin":
        print(pin)
        return
    head = args.receipt
    if cmd in ("preflight", "capture"):
        require(args.server and args.q4, "Specify the frozen local server and Q4 model")
    if args.split == "test" or cmd in ("verify", "attest", "release", "check"):
        require(args.original, "Need the complete unopened original run")
    source = args.original.resolve(strict=True) if args.original else None
    if source:
        require(all(source != tree and tree not in source.parents for tree in (ROOT, FROZEN)),
                "Use external original evidence")
        retained = original(source, args.split)
    if cmd == "preflight":
        base.check_assets(args, "q4")
        print("Registration", pin, "original proof", retained[2]["proof"] if source else "dev")
        return
    require(args.root, "Specify a separate output directory")
    root = args.root.resolve()
    require(all(root != tree and tree not in root.parents and root not in tree.parents
                for tree in (ROOT, FROZEN)),
            "Choose an external output directory")
    if source:
        require(source != root and root not in source.parents and source not in root.parents,
                "Keep original and R1 evidence separate")
    if cmd == "capture":
        capture(args, root, pin, head)
        return
    fresh = q4(root, args.split, pin, head)
    rows, proof = merged(retained, fresh, args.split, pin)
    require(authorize(args) == pin, "Registration changed during replay")
    if cmd == "verify":
        exact(root, {"q4"})
        write_new(root/"predictions.json", rows)
        write_new(root/"proof.json", proof)
        same(root/"predictions.json", rows)
        same(root/"proof.json", proof)
        print("Prediction proof", api.digest(proof))
        return
    attest_or_score(args, root, rows, proof)


if __name__ == "__main__":
    main()
