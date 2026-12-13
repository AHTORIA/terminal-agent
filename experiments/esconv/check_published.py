"""Read-only fact check of S3-ESC's published SASRec scores. No model weights or text."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

import run
import numpy as np
from sklearn import metrics

import audit
import evaluation as ev
from prepare import local_path, sha
from structural import K, Sample, load_split

REV = "f11792eedc6e2c28a05d2714cdec6cac58d98b35"
BLOBS = {
    "valid": (833967, "909b4987662b883f4779ace6fc6f7188c6eefd18"),
    "test": (891325, "8e0f503a8be1525bce3489fcafaa5b4270382d65"),
}


def read_published(split: str, sample: Sample):
    size, expected = BLOBS[split]
    url = f"https://raw.githubusercontent.com/Yerin99/S3-ESC/{REV}/data/sasrec/{split}_probs.json"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=45) as response:
                audit.require(response.url == url, "Unexpected redirect")
                body = response.read(size + 1)
            break
        except (TimeoutError, urllib.error.URLError):
            if attempt == 2:
                raise
            time.sleep(1 + attempt)
    digest = hashlib.sha1(f"blob {len(body)}\0".encode("ascii") + body).hexdigest()
    audit.require(size == len(body) and digest == expected, "Published release changed")
    rows = json.loads(body)
    audit.require(len(rows) == len(sample.labels) and all(
        set(row) == {"dialog_idx", "turn_idx", "pred", "target", "probs"} for row in rows),
        "Unrecognized numerical schema")
    for i, row in enumerate(rows):
        expected = (int(sample.group[i]), sum(x >= 0 for x in sample.prefixes[i]), int(sample.labels[i]))
        if (row["dialog_idx"], row["turn_idx"], row["target"]) != expected:
            raise ValueError(f"{split} row {i} is not aligned with the pinned official release")
    p = np.asarray([row["probs"] for row in rows], dtype=float)
    y = np.asarray([row["pred"] for row in rows])
    audit.require(p.shape == (len(rows), K) and np.isfinite(p).all() and (p >= 0).all()
                  and (p <= 1).all() and y.dtype.kind in "iu", "Invalid published probabilities")
    masses = p.sum(1)
    invalid = int(((y < 0) | (y >= K)).sum())
    mismatches = int((p.argmax(1) != y).sum())
    meta = {"origin": url, "git_blob": digest, "sha256": sha(body),
            "exact_target_matches": len(rows), "invalid": invalid, "argmax_disagreements": mismatches,
            "eight_class_mass_range": [float(masses.min()), float(masses.max())]}
    return meta, y


def descriptive(sample: Sample, y, boot):
    cubes = ev.confusion(sample, y)
    pooled = cubes.sum(0)
    replicate = (boot @ cubes.reshape(len(cubes), -1)).reshape(-1, K, K)
    acc = metrics.accuracy_score(sample.labels, y)
    macro = metrics.f1_score(sample.labels, y, labels=np.arange(K), average="macro", zero_division=0)
    audit.equal(macro, ev.macro(pooled), "macro-F1")
    audit.equal(acc, ev.accuracy(pooled), "accuracy")
    return ({"n": len(y), "correct": int(np.trace(pooled)), "accuracy": float(acc),
             "accuracy_ci": ev.interval(ev.accuracy(replicate)), "macro_f1": float(macro),
             "macro_f1_ci": ev.interval(ev.macro(replicate)),
             "class_f1": ev.class_f1(pooled).tolist(), "predicted_counts": pooled.sum(0).tolist()},
            {"accuracy": ev.accuracy(replicate), "macro_f1": ev.macro(replicate)})


def compare(report, sample: Sample, traces, external, ext_boot, boot):
    results = {}
    strongest = report["strongest_validation_baseline"]
    with np.load(local_path(traces) / "turns.npz", allow_pickle=False) as arrays:
        audit.equal(sample.labels, arrays["target"], "source targets")
        audit.equal(sample.group, arrays["group"], "source conversations")
        for name in ("majority", "markov1", "markov2", "prefix", strongest):
            for raw in (False, True):
                if not raw and name not in ("prefix", strongest):
                    continue
                key = name + ("_untilted" if raw else "")
                y = arrays[name + "_prob"].argmax(1) if raw else arrays[name + "_class"]
                summary, distribution = descriptive(sample, y, boot)
                for metric in ("accuracy", "macro_f1"):
                    if not raw:
                        audit.equal(summary[metric], report["scores"][name][metric], key)
                    summary[metric + "_delta_vs_published"] = summary[metric] - external[metric]
                    summary[metric + "_delta_ci"] = ev.interval(distribution[metric] - ext_boot[metric])
                results[key] = summary
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--local-traces", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Preserve the previous audit and use a new output file")
    selected_path = args.results / "valid" / "selection.json"
    report_path = args.results / "test" / "report.json"
    selected = audit.parse(selected_path)
    run.validate_selection(selected)
    report = audit.parse(report_path)
    audit.require(report["selection_lf_sha256"] == audit.digest(selected_path)
                  and report["code_lf_sha256"] == run.frozen_files(), "Incompatible results")
    output = {"scope": "Exploratory verification of released numeric predictions; no retraining",
              "published_sasrec_accuracy_percent": 33.38, "source_commit": REV,
              "v1_report_lf_sha256": audit.digest(report_path),
              "audit_lf_sha256": audit.digest(Path(__file__)),
              "protocol_lf_sha256": audit.digest(Path(__file__).with_name("EXTERNAL_CHECK.md"))}
    for split in ("valid", "test"):
        sample = Sample.make(load_split(args.cache, split))
        info, y = read_published(split, sample)
        output[split] = info
        if info["invalid"] or info["argmax_disagreements"]:
            print(split, "No comparable eight-class decisions", info["invalid"], info["argmax_disagreements"])
            continue
        boot = np.random.default_rng(419).multinomial(sample.dialogues, np.full(
            sample.dialogues, 1/sample.dialogues), size=5000).astype(float)
        summary, ext_boot = descriptive(sample, y, boot)
        info["sasrec"] = summary
        print(split, "archived SASRec", summary["n"], summary["accuracy"], summary["macro_f1"])
        if split == "test":
            info["matches_paper_after_rounding"] = round(summary["accuracy"] * 100, 2) == 33.38
            info["v1_comparisons"] = compare(report, sample, args.local_traces, summary, ext_boot, boot)
    run.dump(args.out, output)


if __name__ == "__main__":
    main()
