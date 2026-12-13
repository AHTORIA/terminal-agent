"""Recompute ESConv primary results from unordered public counts, optionally verify local turns."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import run
import numpy as np
from sklearn import metrics

from prepare import NAMES, local_path, sha
from structural import K, Sample, load_split

CLASSES = np.arange(K)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def equal(x, y, name):
    np.testing.assert_allclose(x, y, atol=1e-11, rtol=1e-11, err_msg=name)


def parse(path: Path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path: Path):
    return sha(path.read_text(encoding="utf8").encode())


def read_traces(folder, report):
    rows = []
    for i, trace in enumerate(report["traces"]):
        name = f"counts-{i:02d}.jsonl"
        require(trace["file"] == name and trace["lf_sha256"] == digest(folder / name),
                "Unexpected prediction summary or fingerprint")
        for line in (folder / name).read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            require(set(row) == {"row", "target", "predictions"} and row["row"] == len(rows),
                    "Rows out of order or unknown fields")
            require(set(row["predictions"]) == set(report["scores"]), "Inconsistent methods")
            rows.append(row)
    require(len(rows) == report["test_dialogues"] == 195, "Incorrect dialogue count")
    target = np.asarray([r["target"] for r in rows])
    require(target.shape == (len(rows), K) and target.dtype.kind in "iu" and (target >= 0).all(),
            "Incorrect class counts")
    all_preds = {}
    for name in report["scores"]:
        entries = [r["predictions"][name] for r in rows]
        require(all(len(row) == 3 for row in entries), "Only totals are allowed")
        pred, hits, nll = (np.asarray(values) for values in zip(*entries))
        for x in (pred, hits):
            require(x.shape == target.shape and x.dtype.kind in "iu" and (x >= 0).all(),
                    "Invalid prediction counts")
        require((hits <= np.minimum(target, pred)).all() and (pred.sum(1) == target.sum(1)).all(),
                "Impossible class distribution")
        if name == "repeat":
            require(all(v is None for v in nll), "Repeat does not give probabilities")
            nll = None
        else:
            require(nll.shape == (len(rows),) and np.isfinite(nll).all() and (nll >= 0).all(),
                    "Invalid dialogue log loss")
        # Group the terms used in each F1 numerator and denominator.
        all_preds[name] = (np.concatenate([2*hits, target + pred], axis=1), nll)
    return target, all_preds


def f1_terms(values):
    num, den = np.split(values, 2, axis=-1)
    return np.divide(num, den, where=den > 0, out=np.zeros_like(num, dtype=float))


def macro(values):
    return f1_terms(values).mean(axis=-1)


def ci95(values):
    return np.percentile(values, (2.5, 97.5))


def check_public(target, stats, report, strata):
    n = len(target)
    np.testing.assert_equal(target.sum(), report["test_n"])
    counts = target.sum(1)
    boot = np.random.default_rng(419).multinomial(n, np.full(n, 1/n), size=5000)
    swap = np.random.default_rng(420).integers(0, 2, size=(10000, n)).astype(float)
    total = boot @ counts.astype(float)
    boot_f1 = {}
    for name, (v, nll) in stats.items():
        summary = report["scores"][name]
        m = np.asarray(summary["labels_by_predicted"])
        equal(m.sum(0), summary["predicted_counts"], name)
        equal(m.sum(1), summary["target_counts"], name)
        equal(m.sum(1), target.sum(0), name)
        equal(m.sum(0) + m.sum(1), v[:, K:].sum(0), name)
        equal(m.diagonal()*2, v[:, :K].sum(0), name)
        equal(f1_terms(v.sum(0)), summary["f1_per_class"], name)
        equal(macro(v.sum(0)), summary["macro_f1"], name)
        hits = v[:, :K].sum(1) / 2
        equal(hits.sum()/counts.sum(), summary["accuracy"], name)
        equal((hits/counts).mean(), summary["dialogue_mean_accuracy"], name)
        boot_f1[name] = macro(boot @ v.astype(float))
        equal(ci95(boot_f1[name]), summary["macro_f1_ci"], name)
        equal(ci95((boot @ hits)/total), summary["accuracy_ci"], name)
        if nll is not None:
            equal(nll.sum()/counts.sum(), summary["nll"], name)
            equal(ci95((boot @ nll)/total), summary["nll_ci"], name)
        for subgroup_labels in (["after_seeker", "consecutive"],
                                [key for key in strata[name] if key.startswith("earlier_")]):
            blocks = [strata[name][label] for label in subgroup_labels]
            equal(sum(b["n"] for b in blocks), counts.sum(), name)
            equal(sum(b["correct"] for b in blocks), hits.sum(), name)
            equal(np.asarray([b["support"] for b in blocks]).sum(0), target.sum(0), name)
    comparisons = [("prefix", other, "macro_f1") for other in dict.fromkeys(
        ("markov1", report["strongest_validation_baseline"]))]
    comparisons.append(("with_style", "without_style", "nll_drop"))
    require(comparisons == [(r["method"], r["other"], r["metric"]) for r in report["paired"]],
            "Primary comparison family changed")
    p_values = []
    for result in report["paired"]:
        a, b = result["method"], result["other"]
        ca, la = stats[a]
        cb, lb = stats[b]
        if result["metric"] == "macro_f1":
            effect = macro(ca.sum(0)) - macro(cb.sum(0))
            boot_effect = boot_f1[a] - boot_f1[b]
            null = macro(swap @ cb + (1-swap) @ ca) - macro(swap @ ca + (1-swap) @ cb)
        else:
            effect = (lb.sum()-la.sum())/counts.sum()
            boot_effect = ((boot @ lb) - (boot @ la))/total
            null = ((1 - swap) @ (lb-la) + swap @ (la-lb))/counts.sum()
        p = (1 + np.sum(abs(null) >= abs(effect) - 1e-12))/(1 + len(swap))
        equal(result["effect"], effect, a)
        equal(result["ci"], ci95(boot_effect), a)
        equal(result["p_two_sided"], p, a)
        p_values.append(p)
    for i, idx in enumerate(np.argsort(p_values)):
        result = report["paired"][idx]
        p_adjusted = min(1., max((len(p_values)-j)*p for j, p in enumerate(sorted(p_values)[:i+1])))
        equal(result["p_holm"], p_adjusted, "Holm adjustment")
        verdict = result["effect"] >= .01 and result["ci"][0] > 0 and p_adjusted <= .05
        require(result["passes"] == verdict and result["threshold"] == .01, "Decision rule differs")


def check_turns(cache, traces, report, public, strata, selected):
    sample = Sample.make(load_split(local_path(cache), "test"))
    counts = np.asarray(selected["train_support"])
    expected_counts = np.bincount(Sample.make(load_split(local_path(cache), "train")).labels)
    equal(counts, expected_counts, "training priors")
    pi = (counts + .5)/(counts.sum() + .5*K)
    with np.load(local_path(traces) / "turns.npz", allow_pickle=False) as arrays:
        equal(sample.labels, arrays["target"], "official targets")
        equal(sample.group, arrays["group"], "official dialogue IDs")
        for name, summary in report["scores"].items():
            y, p = arrays[name + "_class"], arrays[name + "_prob"]
            equal(p.sum(1), 1, name)
            require(np.isfinite(p).all() and (p >= 0).all(), "Invalid probabilities")
            equal(y, (p / np.power(pi, summary["config"]["tilt"])).argmax(1), name)
            matrix = metrics.confusion_matrix(sample.labels, y, labels=CLASSES)
            equal(matrix, summary["labels_by_predicted"], name)
            equal(metrics.f1_score(sample.labels, y, labels=CLASSES, average="macro", zero_division=0),
                  summary["macro_f1"], name)
            equal(metrics.accuracy_score(sample.labels, y), summary["accuracy"], name)
            vectors, summed_loss = public[name]
            hist = np.zeros((sample.dialogues, K), dtype=int)
            np.add.at(hist, (sample.group, y), 1)
            np.add.at(hist, (sample.group, sample.labels), 1)
            equal(hist, vectors[:, K:], name)
            hits = np.zeros_like(hist)
            np.add.at(hits, (sample.group, y), 2*(sample.labels == y))
            equal(hits, vectors[:, :K], name)
            if name != "repeat":
                losses = -np.log(np.clip(p[np.arange(len(y)), sample.labels], 1e-12, 1.))
                equal(np.bincount(sample.group, weights=losses), summed_loss, name)
            previous = np.asarray([sum(x >= 0 for x in prefix) for prefix in sample.prefixes])
            last_supporter = np.asarray([prefix[-1] != -1 for prefix in sample.prefixes])
            groups = {"consecutive": last_supporter, "after_seeker": ~last_supporter}
            for key, left, right in (("0", 0, 1), ("1", 1, 2), ("2", 2, 3), ("3-4", 3, 5),
                                     ("5-8", 5, 9), ("9-16", 9, 17), ("17+", 17, np.inf)):
                groups["earlier_" + key] = (previous >= left) & (previous < right)
            for key, mask in groups.items():
                block = strata[name][key]
                equal(mask.sum(), block["n"], name)
                equal(metrics.f1_score(sample.labels[mask], y[mask], labels=CLASSES,
                                       average="macro", zero_division=0), block["macro_f1"], name)
                equal(metrics.accuracy_score(sample.labels[mask], y[mask]), block["accuracy"], name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Directory containing valid/ and test/")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--local-traces", type=Path)
    args = parser.parse_args()
    if (args.cache is None) != (args.local_traces is None):
        parser.error("Provide both --cache and --local-traces or neither")
    valid = args.results / "valid"
    folder = args.results / "test"
    selected = parse(valid / "selection.json")
    report = parse(folder / "report.json")
    strata = parse(folder / "strata.json")
    run.validate_selection(selected)
    require(digest(valid / "selection.json") == report["selection_lf_sha256"], "Selection changed")
    normalized = (json.dumps(parse(valid / "manifest.json"), indent=2) + "\n").encode()
    require(sha(normalized) == run.MANIFEST_LF_SHA256, "Source edition changed")
    require(report["code_lf_sha256"] == run.frozen_files()
            and report["split_sha256"] == run.DIGESTS
            and report["strongest_validation_baseline"] == selected["strongest_baseline"]
            and report["labels"] == list(NAMES), "Incompatible evaluation")
    for name, row in selected["chosen"].items():
        require(report["scores"][name]["config"] == row["config"], "Changed selected hyperparameters")
    target, stats = read_traces(folder, report)
    check_public(target, stats, report, strata)
    print(f"Public counts verified: {len(target)} conversations, {target.sum()} targets, "
          f"{len(stats)} methods/diagnostics, {len(report['paired'])} paired tests.")
    if args.cache is not None:
        check_turns(args.cache, args.local_traces, report, stats, strata, selected)
        print("Local decisions, dataset labels, confusion matrices and sklearn metrics verified.")


if __name__ == "__main__":
    main()
