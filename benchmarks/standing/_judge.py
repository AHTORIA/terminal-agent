"""R30 isolated scorer. Run only by the independent evaluator after freeze."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
import _qa
import api
from _qa import check, digest, packed, sha


def verify_app(adapter, files, pin):
    check(sha(files) == pin, "implementation manifest digest mismatch")
    inventory = json.loads(files.read_bytes())
    check(type(inventory) is dict and inventory, "empty implementation inventory")
    name = adapter.resolve().relative_to(ROOT).as_posix()
    check(name in inventory, "adapter missing from frozen implementation")
    for path, expected in inventory.items():
        file = (ROOT / path).resolve()
        check(file.is_relative_to(ROOT) and file.relative_to(ROOT).as_posix() == path,
              "use repository-relative implementation paths")
        check(file.is_file() and sha(file) == expected, "implementation content mismatch")
    return name


def stream(proc, msg):
    proc.stdin.write(packed(msg) + b"\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("adapter process terminated")
    try:
        return json.loads(line)
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise RuntimeError("adapter did not return one JSON object") from None


def collect(adapter, rows):
    """Collect all observations before exposing any summary or writing any result."""
    command = [sys.executable, "-I", "-B", "-X", "utf8", str(HERE/"api.py"), "worker", str(adapter.resolve())]
    env = {**os.environ, "LANGCHAIN_TRACING_V2":"false", "LANGSMITH_TRACING":"false",
           "HF_HUB_OFFLINE":"1", "TRANSFORMERS_OFFLINE":"1", "OMP_NUM_THREADS":"1",
           "OPENBLAS_NUM_THREADS":"1", "MKL_NUM_THREADS":"1"}
    outputs = []
    with subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL) as proc:
        try:
            for row in rows:
                check(stream(proc, {"open": True}) == {"ready": True}, "worker not ready")
                predictions = []
                for turn in row["turns"]:
                    obs = {k:turn[k] for k in ("text", "now", "new_session")}
                    predictions.append(api.validate(stream(proc, obs)))
                check(stream(proc, {"close": True}) == {"closed": True}, "worker cleanup failed")
                outputs.append(dict(id=row["id"], predictions=predictions))
            proc.stdin.close()
            check(proc.wait(timeout=30) == 0, "worker exit status")
            check(proc.stdout.read() == b"", "extra worker output")
        finally:
            if proc.poll() is None:
                proc.kill()
    return outputs


def ordered(split, frozen):
    rows = _qa._sealed.build() if split == "test" else api.dev()
    check(digest(rows) == frozen[split]["data_sha256"], "dataset contents changed")
    return sorted(rows, key=lambda r: digest(["r30-order-v1", r["id"]]))


def grade(rows, outputs):
    """Replay with no adapter import. Reject incomplete, reordered or extra answers."""
    check(len(rows) == len(outputs), "incomplete prediction list")
    for row, saved in zip(rows, outputs, strict=True):
        check(set(saved) == {"id","predictions"} and saved["id"] == row["id"], "wrong trajectory")
        check(len(saved["predictions"]) == len(row["turns"]), "missing turn")
    replies = iter(outputs)

    class Replay:
        def __init__(self):
            self.states = iter(next(replies)["predictions"])

        def step(self, **_):
            return next(self.states)

    return api._score(rows, Replay)


def make_record(split, adapter, pin, rows, outputs):
    return dict(split=split, world=sha(_qa.LOCK), adapter=adapter,
                files_sha256=pin, prediction_digest=digest(outputs), scores=grade(rows, outputs))


def joint_passes(rows, outputs):
    """One value per family x slot x scenario, requiring every trajectory to pass."""
    grade(rows, outputs)
    passed = {}
    for row, saved in zip(rows, outputs, strict=True):
        key = (row["family"], row["slot"], row["kind"])
        ok = saved["predictions"] == [turn["expected"] for turn in row["turns"]]
        passed[key] = passed.get(key, True) and ok
    return passed


def table(left, right):
    check(left.keys() == right.keys(), "joint units differ")
    return dict(both=sum(left[k] and right[k] for k in left),
                left_only=sum(left[k] and not right[k] for k in left),
                right_only=sum(not left[k] and right[k] for k in left),
                neither=sum(not left[k] and not right[k] for k in left), n=len(left))


def compare(folders):
    """Return summaries only. No raw turns, expected outputs or individual labels."""
    check(len(folders) >= 2, "need at least two runs")
    frozen = _qa.check_files()
    records = [replay(folder) for folder in folders]
    split = records[0]["split"]
    check(all(r["split"] == split for r in records), "cannot pair different splits")
    rows = ordered(split, frozen)
    passes, runs = [], []
    for folder, record in zip(folders, records, strict=True):
        saved = json.loads((folder/"predictions.json").read_bytes())
        check(digest(saved) == record["prediction_digest"], "predictions changed")
        flags = joint_passes(rows, saved)
        check(dict(correct=sum(flags.values()), n=len(flags)) == record["scores"]["joint"], "joint mismatch")
        passes.append(flags)
        runs.append({k:record[k] for k in ("adapter", "files_sha256", "prediction_digest")})
    pairs = [dict(left=i, right=j, **table(passes[i], passes[j]))
             for i, j in combinations(range(len(runs)), 2)]
    return dict(world=sha(_qa.LOCK), split=split, unit="family/slot/kind", runs=runs, pairs=pairs)


def replay(folder):
    frozen = _qa.check_files()
    record = json.loads((folder/"summary.json").read_bytes())
    outputs = json.loads((folder/"predictions.json").read_bytes())
    split = record["split"]
    check(split in ("dev", "test"), "invalid split")
    reference = make_record(split, record["adapter"], record["files_sha256"], ordered(split, frozen), outputs)
    check(record == reference, "saved scores not reproduced")
    return record


def run(split, adapter, files, pin, destination):
    check(not destination.exists(), "choose a fresh score directory")
    frozen = _qa.check_files()
    name = verify_app(adapter, files, pin)
    rows = ordered(split, frozen)
    outputs = collect(adapter, rows)
    check(frozen == _qa.check_files() and verify_app(adapter, files, pin) == name, "changed during run")
    record = make_record(split, name, pin, rows, outputs)
    destination.mkdir(parents=True, exist_ok=False)
    for path, obj in [("predictions.json", outputs), ("summary.json", record)]:
        with (destination/path).open("x", encoding="utf8", newline="\n") as f:
            json.dump(obj, f, ensure_ascii=False, sort_keys=True, indent=2 if path == "summary.json" else None)
            f.write("\n")
    check(replay(destination) == record, "independent disk replay failed")
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true")
    mode.add_argument("--dev", action="store_true")
    mode.add_argument("--replay", type=Path)
    mode.add_argument("--compare", type=Path, nargs="+")
    p.add_argument("--adapter", type=Path)
    p.add_argument("--files", type=Path)
    p.add_argument("--pin")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.replay is not None:
        result = replay(args.replay)
    elif args.compare:
        result = compare(args.compare)
        if args.out:
            args.out.mkdir(parents=True, exist_ok=False)
            file = args.out / "pairs.json"
            with file.open("x", encoding="utf8", newline="\n") as f:
                json.dump(result, f, ensure_ascii=False, sort_keys=True, indent=2)
                f.write("\n")
            check(json.loads(file.read_bytes()) == result, "paired summary mismatch")
    else:
        if not (args.adapter and args.files and args.pin and args.out):
            p.error("scoring requires --adapter --files --pin --out")
        result = run("test" if args.test else "dev", args.adapter, args.files, args.pin, args.out)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
