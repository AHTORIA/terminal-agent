"""Post-hoc gate sensitivity, thresholds learned only from training blocks."""
from __future__ import annotations

import argparse
import hashlib
import json
import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

from data import HERE, ROOT, WORK, goals, require
from goals import text_risk
from run import compact, compare, source_receipts


def train_only_threshold(train):
    groups = sorted({r.block for r in train})
    fold = {group: i % 4 for i, group in enumerate(groups)}
    out = np.full(len(train), np.nan)
    for i in range(4):
        fitted = [r for r in train if fold[r.block] != i]
        ids = [j for j, r in enumerate(train) if fold[r.block] == i]
        require(not {r.block for r in fitted} & {train[j].block for j in ids}, "Training clusters overlap")
        out[ids] = text_risk(fitted, [train[j] for j in ids])
    require(np.isfinite(out).all(), "Missing out-of-fold risk")
    scores = out[np.array([r.target == 0 for r in train])]
    threshold = float(np.quantile(scores, .95, method="higher"))
    return {"cutoff": threshold, "negatives": len(scores), "false_alarms": int((scores > threshold).sum()),
            "fold_blocks": [sum(value == i for value in fold.values()) for i in range(4)]}


def report(rows, predicted, external=False):
    require(len(rows) == len(predicted), "Unexpected output count")
    blocks = sorted({r.block for r in rows})
    counts = np.zeros((len(blocks), 4), dtype=int)
    for r, flag in zip(rows, predicted):
        label = (sum(r.raters) >= 4) if external else bool(r.target)
        index = (0 if label else 2) + (0 if flag else 1)
        counts[blocks.index(r.block), index] += 1
    w = np.random.default_rng(204024).multinomial(len(blocks), [1 / len(blocks)] * len(blocks), 2000)
    tp, fn, fp, tn = counts.sum(axis=0).tolist()
    a, b, c, d = (w @ counts).T

    def rate(x, den, xb, db):
        valid = db > 0
        bounds = np.quantile(xb[valid] / db[valid], [.025, .975]).tolist() if valid.any() else None
        return {"estimate": x / den if den else None, "ci": bounds, "usable_draws": int(valid.sum())}

    return {"n": len(rows), "groups": len(blocks), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": rate(tp, tp + fp, a, a + c), "recall": rate(tp, tp + fn, a, a + b),
            "fpr": rate(fp, fp + tn, c, c + d)}


def analyze():
    train, dev, meta = goals()
    operating_point = train_only_threshold(train)
    scores = text_risk(train, dev)
    receipts = source_receipts()
    for name in ["calibration.py", "CALIBRATION.md"]:
        path = HERE / name
        receipts[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_text("utf8").encode()).hexdigest()
    results = {"training": operating_point, "split": meta["split_sha256"], "sources_lf_utf8": receipts}
    for label, flags in [("default", scores >= .5), ("train_quantile", scores > operating_point["cutoff"])]:
        results[label] = {"all": report(dev, flags)}
        for key in (0, 1, 2, 3, "external"):
            mask = np.array([r.raters is not None if key == "external" else r.family == key for r in dev])
            rows = [r for r, valid in zip(dev, mask) if valid]
            results[label]["external" if key == "external" else "F" + str(key)] = report(
                rows, flags[mask], key == "external")
    base = json.loads((HERE / "dev.json").read_text("utf-8"))["gdb"]["development"]["all"]["scores"]["reply_tfidf"]
    require(all(results["default"]["all"][k] == base[k] for k in ["n", "tp", "fp", "fn", "tn"]),
            "Default operating point differs")
    return compact(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    out = analyze()
    encoded = (json.dumps(out, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    stamp = hashlib.sha256(encoded).hexdigest()
    if args.verify:
        compare(json.loads((HERE / "risk.json").read_text("utf8")), out)
        print("verified post-hoc sensitivity")
    if args.save:
        dest = WORK / f"risk-{stamp[:12]}.json"
        require(dest.resolve().parent == WORK.resolve() and not WORK.resolve().is_relative_to(ROOT),
                "Invalid output location")
        if dest.exists():
            require(dest.read_bytes() == encoded, "Conflicting file")
        else:
            with dest.open("xb") as stream:
                stream.write(encoded)
    print("SHA-256", stamp)
    print("training", json.dumps(out["training"]))
    print("dev", json.dumps(out["train_quantile"]["all"]))
