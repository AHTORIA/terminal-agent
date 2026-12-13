"""Recompute R30 endpoints from the saved official prediction receipts only."""
from collections import Counter
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"benchmarks/standing"))
import _judge
from _sealed import build

BASE = ROOT / "results/r30"
ARMS = ("replay","no_deadlines","one_timer","candidate")
PIN = "66a9737ce1647c4a97e0c12c3deca3b13bebee2fb5a86902b79110500ab8d71d"


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def main():
    folders = [BASE/arm for arm in ARMS]
    pairs = _judge.compare(folders)
    if pairs != read(BASE/"joint/pairs.json"):
        raise ValueError("Joint counts disagree")
    if read(BASE/"archive_graph.failure.json")["grades_available"]:
        raise ValueError("No archived graph score is recoverable")
    gold = {r["id"]:r["turns"] for r in build()}
    predictions = {}
    for arm, folder in zip(ARMS, folders):
        record = _judge.replay(folder)
        if record["files_sha256"] != PIN:
            raise ValueError("Unexpected pin")
        predictions[arm] = {r["id"]:r["predictions"] for r in read(folder/"predictions.json")}
        counts = Counter()
        for key, targets in gold.items():
            actual = predictions[arm][key]
            fail = next((i for i,(p,t) in enumerate(zip(actual,targets,strict=True)) if p != t["expected"]), None)
            counts[fail] += 1
        if counts[None] != record["scores"]["strict"]["correct"]:
            raise ValueError("Strict counts disagree")
        print(arm, dict(counts), record["scores"]["strict"], record["scores"]["turns"])
    current = predictions["candidate"]
    missing = Counter()
    for key, rows in current.items():
        for slot,value in gold[key][0]["expected"]["base"].items():
            if rows[0]["base"].get(slot) != value:
                missing[slot] += 1
    print("Incorrect or absent defaults in initial positions", dict(missing))
    print("Trajectories with any difference from the shipped graph",
          {k:sum(current[key] != p[key] for key in gold) for k,p in predictions.items()})


if __name__ == "__main__":
    main()
