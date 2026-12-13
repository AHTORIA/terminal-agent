"""R09 locked command. Check reads only development material; run writes forecasts before scores."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parent
DEFAULT_DEV = ROOT / "results" / "r09"
LOCK = HERE / "frozen.json"
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")
for var in THREADS:
    os.environ[var] = "1"

PREDICT = ("predict.py", "deletion_predict.py", "rerank.py", "style.py", "hybrid.py")
SCORE = ("score.py", "deletion_score.py", "rerank_score.py", "style_score.py", "audit.py")
CONTRACTS = ("PROTOCOL.md", "DELETION.md", "RERANK.md", "STYLE.md", "TRANSFER.md")
LOCAL = PREDICT + SCORE + ("local_support.py", "person_folds.py", "run.py") + CONTRACTS
SOURCES = ("ranking.py", "encoders.py", "fetch_encoders.py", "esmemeval/esm_data.py", "esmemeval/esm_score.py")
PARTS = ("", "-deletion", "-rank", "-style", "-hybrid")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def source_lock():
    """Line-ending-independent source hashes and versioned subset of the encoder manifest."""
    paths = [HERE / name for name in LOCAL] + [EXP / name for name in SOURCES]
    files = {p.relative_to(ROOT).as_posix(): digest(p.read_text(encoding="utf8").encode()) for p in paths}
    model = file(EXP / "encoders.json")
    return dict(sources_sha256_lf=files,
                encoders={k: model[k] for k in ("bge-small-en-v1.5", "ms-marco-MiniLM-L-6-v2")})


def dev_hashes(folder):
    paths = [folder / f"dev{suffix}-predictions.json" for suffix in PARTS]
    paths += [folder / f"dev{suffix}.json" for suffix in (*PARTS[:-1], "-audit")]
    return {p.name: digest(p.read_bytes()) for p in paths}


def check_code():
    contract = file(LOCK)
    require(source_lock() == contract["sources"], "R09 source or encoder manifest differs from frozen version")
    return contract


def check_receipts(folder):
    from audit import verify_links
    from predict import load, sha
    contract = check_code()
    require(dev_hashes(folder) == contract["development"], "Unexpected frozen development output")
    audit = load(folder / "dev-audit.json")
    require(audit["parents"] == verify_links(folder, "dev")
            and audit["source"] == sha((HERE / "audit.py").read_text(encoding="utf8"))
            and audit["exact_hybrid_reconstruction"] == audit["n"] == 333,
            "Failed development audit")


def check(data, plan, r04, encoders, folder):
    # No test paths, even for stat() or enumeration. No download or model inference.
    check_receipts(folder)
    from predict import BGE_EN, load_scores, read_cache, sha
    from fetch_encoders import MODELS, verify
    for path, rec in MODELS[BGE_EN]["files"].items():
        require(verify(encoders / BGE_EN / path, rec), "Missing or corrupt local BGE file")
    dev = file(folder / "dev-predictions.json")
    probes = read_cache(data, "dev", "queries")
    expected = {k for group in probes for k in group["queries"]}
    es, _, panels, upstream = load_scores(data, "dev", plan, r04)
    require(dev["rows"].keys() == expected == panels.keys() == es.keys(), "Dev keys changed")
    require(all(dev["upstream"]["dev"][k] == v for k, v in upstream.items()), "Upstream caches changed")
    require(len(probes) == 6 and len(expected) == 333, "Wrong development split")
    print("checked read-only", len(LOCAL) + len(SOURCES), "source files, 10 outputs, 333 dev rows,",
          "BGE, ESM1 and R04. Frozen SHA-256", sha(LOCK.read_bytes()))


def build(args):
    """Validate flags before constructing a list. This method never opens a data path."""
    test = args.split == "holdout"
    require(test == args.release_holdout, "Explicit --split holdout --release-holdout required together")
    require(args.mode != "check" or not test, "check is restricted to development files")
    if args.mode in ("check", "run"):
        require(all([args.plan, args.r04, args.encoders]), "Need development --plan, --r04 and --encoders")
    require((test and args.mode == "run") == bool(args.test_plan and args.test_r04)
            and bool(args.test_plan) == bool(args.test_r04), "Unexpected or incomplete test plan and R04 pair")
    if args.mode == "check":
        require(not args.out, "check is read-only and does not accept --out")
        return []
    require(args.out, "Need an isolated --out directory")
    prefix = args.out / args.split
    predictions = [Path(str(prefix) + suffix + "-predictions.json") for suffix in PARTS]
    scores = [Path(str(prefix) + suffix + ".json") for suffix in (*PARTS[:-1], "-audit")]
    main, deletion, rank, style, _ = predictions
    flags = ["--data", args.data] + (["--split", "holdout", "--release-holdout"] if test else [])
    commands = []
    if args.mode == "run":
        dev = ["--plan", args.plan, "--r04", args.r04, "--encoders", args.encoders]
        target = ["--plan", args.test_plan if test else args.plan, "--r04", args.test_r04 if test else args.r04]
        pair = ["--test-plan", args.test_plan, "--test-r04", args.test_r04] if test else []
        frozen = ["--development", args.development / "dev-predictions.json"] if test else []
        commands.extend(zip(PREDICT, predictions, [
            dev + pair + frozen,
            dev + pair + ["--predictions", main],
            target + ["--predictions", main, "--deletion", deletion],
            ["--predictions", main, "--encoders", args.encoders],
            target[:2],
        ], strict=True))
    commands.extend(zip(SCORE, scores, [
        ["--predictions", main],
        ["--predictions", main, "--deletion", deletion],
        ["--predictions", rank],
        ["--predictions", main, "--style", style],
        ["--folder", args.out],
    ], strict=True))
    return [[sys.executable, "-B", str(HERE / script), *map(str, flags + options), "--out", str(out)]
            for script, out, options in commands]


def parse(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("check", "run", "rescore"))
    cli.add_argument("--data", type=Path, required=True)
    for name in ("plan", "r04", "encoders", "test-plan", "test-r04", "out"):
        cli.add_argument("--" + name, type=Path)
    cli.add_argument("--development", type=Path, default=DEFAULT_DEV)
    cli.add_argument("--split", choices=("dev", "holdout"), default="dev")
    cli.add_argument("--release-holdout", action="store_true")
    return cli.parse_args(argv)


def main():
    args = parse()
    commands = build(args)
    check_code()
    if args.mode == "check" or (args.mode == "run" and args.split == "holdout"):
        check(args.data, args.plan, args.r04, args.encoders, args.development)
    if args.mode == "check":
        return
    if args.mode == "rescore":
        for suffix in PARTS:
            require((args.out / f"{args.split}{suffix}-predictions.json").is_file(),
                    "All prediction files must exist before scoring")
    for i, cmd in enumerate(commands):
        print(f"R09 {i+1}/{len(commands)}", Path(cmd[2]).name, flush=True)
        subprocess.run(cmd, check=True)
    from audit import verify_links
    final = file(args.out / f"{args.split}-audit.json")
    require(verify_links(args.out, args.split) == final["parents"], "Post-run audit mismatch")
    print("R09 complete", args.split, final["n"], "questions, all five chains checked")


if __name__ == "__main__":
    main()
