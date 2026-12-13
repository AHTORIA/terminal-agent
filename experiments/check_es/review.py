"""Recheck ES-MemEval receipts after authorized release. No network, training or model calls."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

sys.path.insert(0, str(Path(__file__).resolve().parent))
from integrity_es import RESULTS, document, lock_check, require, sha
from rebuild import collect
from signals import gate_checks, heldout_thresholds, masking
from stats_es import compare, coverage


def direct_effects(dev, holdout):
    """Post-hoc standardization. Only the mixture of availability strata is held fixed."""
    target = dev["coverage"]
    result = {}
    for name in ("hybrid", "bge", "ce", "pair_bounded"):
        old = dev["retrieval"]["rates"][name]
        new = holdout["retrieval"]["rates"][name]
        adjusted = (target["full"]*new["full"] + target["partial"]*new["partial"]) / target["positive"]
        result[name] = dict(dev=old["recall"], holdout=new["recall"], holdout_with_dev_mix=adjusted)
    return result


def validate_panel(meta, samples, split):
    folder = RESULTS / ("r04-esm-" + split)
    panel = document(folder / "diagnostic.json")
    require(panel["counts"]["queries"] == samples, "Different R04 population")
    for m in ("bounded", "interaction", "two-sided", "expanded"):
        require(panel["metrics"][m] == meta["metrics"][m], "R04 shared control drift")
    return dict(patterns=panel["counts"],
                recall={m: v["all_positive"]["recall_at_5"] for m, v in panel["metrics"].items()})


def run(data, panels):
    report = dict(receipts=lock_check())
    identities, train_text, calibration = set(), set(), None
    for split in ("dev", "holdout"):
        labels, orders, raw, groups, meta, panel = collect(data, panels, split)
        actors = {item["actor"] for item in labels.values()}
        require(identities.isdisjoint(actors), "Split collision")
        identities.update(actors)
        fingerprints = [v[4] for v in meta.values()]
        collision_count = sum(d in train_text for d in fingerprints)
        if split == "dev":
            calibration = raw, labels
            train_text = set(fingerprints)
        else:
            report["thresholds_recovered"] = heldout_thresholds(*calibration, raw)
        report[split] = dict(coverage=coverage(labels), reconstructed=len(labels), people=len(groups),
                             within_split_duplicate_questions=len(fingerprints)-len(set(fingerprints)),
                             matching_development_text=collision_count,
                             retrieval=compare(split, labels, orders, groups, panel),
                             action=gate_checks(split, labels, orders, raw, groups, meta),
                             r04_reported_diagnostics=validate_panel(panel, len(labels), split),
                             masking=masking(split, labels, raw, meta))
        del orders, meta, panel, groups
    report["posthoc_visibility"] = direct_effects(report["dev"], report["holdout"])
    return report


def rounded(report):
    if isinstance(report, dict):
        return {k: rounded(v) for k, v in report.items()}
    if isinstance(report, list):
        return [rounded(v) for v in report]
    return round(float(report), 9) if isinstance(report, float) else report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Local ESM1 dev + released holdout cache")
    parser.add_argument("--panels", required=True, type=Path, help="Parent of r04-esm-dev and r04-esm-holdout")
    parser.add_argument("--out", type=Path, help="New aggregate JSON file. Omit to verify published bytes")
    args = parser.parse_args()

    def offline(event, values):
        if event in ("socket.connect", "socket.sendto", "socket.getaddrinfo", "subprocess.Popen", "os.system"):
            raise RuntimeError("Local files only")

    sys.addaudithook(offline)
    require(not args.out or not args.out.exists(), "Select an unused output file")
    result = rounded(run(args.data.resolve(), args.panels.resolve()))
    blob = (json.dumps(result, ensure_ascii=True, allow_nan=False, sort_keys=True, indent=2) + "\n").encode()
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open("xb") as file:
            file.write(blob)
    else:
        require(blob == (RESULTS / "check_es/review.json").read_bytes(), "Different aggregate")
    print("Independent ES-MemEval recheck: 333 + 694 rankings, SHA256", sha(blob))
    print("Held-out R09H", result["holdout"]["retrieval"]["effects"]["hybrid_minus_bge"])


if __name__ == "__main__":
    main()
