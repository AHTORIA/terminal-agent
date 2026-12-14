"""Propose dual witnesses using a rounded log-LR convolution. Bounds are exact in lower.py."""
import argparse
import json
from math import exp, log
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lower as exact


def propose(probabilities):
    import numpy as np
    granularity = 1024
    offset = 0
    dist = np.ones(1)
    for a, b in probabilities:
        p = b / exact.BASE
        low = round(granularity * log((exact.BASE-b)/(exact.BASE-a)))
        high = round(granularity * log(b / a))
        offset += low
        step = high - low
        out = np.zeros(len(dist)+step)
        out[:len(dist)] += dist * (1-p)
        out[step:] += dist * p
        dist = out
    idx = np.searchsorted(np.cumsum(dist), float(1-exact.COVERAGE), side="left")
    return int(round(exact.C_SCALE * exp(-(int(idx)+offset)/granularity)))


def generate(step=128):
    multipliers = {name: [] for name in exact.SCALES}
    for key, _, target, first in exact.grid(step):
        probs = exact.pairs(exact.SCALES[key][0], target, first)
        multipliers[key].append(propose(probs))
    answers = exact.evaluate(step, multipliers)
    return dict(step=step, multipliers=multipliers, rational=exact.signature(answers))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=exact.DEFAULT, type=Path)
    parser.add_argument("--step", default=128, type=int)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh path")
    result = generate(args.step)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="ascii", newline="\n") as f:
        print(json.dumps(result, sort_keys=True, separators=(",", ":")), file=f)
    for name, vals in result["rational"].items():
        print(name, {k: exact.downward(exact.F(*x)) for k, x in vals.items()})
