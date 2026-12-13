"""Select on validation before invoking the held-out lane. See PROTOCOL.md."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
from time import perf_counter, process_time

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import psutil
import scipy
import sklearn
import threadpoolctl

from prepare import NAMES, SOURCES, URL, local_path, sha
from structural import (Config, DIGESTS, Sample, fit_predict, grid,
                        load_split, prior, rollout, shuffled)
import evaluation as ev

HERE = Path(__file__).resolve().parent
MANIFEST_LF_SHA256 = "57445176c7d0b87e837061a2ea1c759095d1c5b4dd36fea996707f1d1c43b44f"


def frozen_files():
    return {name: sha((HERE / name).read_text(encoding="utf8").encode("utf8"))
            for name in ("PROTOCOL.md", "prepare.py", "run.py", "structural.py", "evaluation.py")}


def environment():
    return {"os": platform.system(), "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "sklearn": sklearn.__version__, "threads": 1,
            "psutil": psutil.__version__, "threadpoolctl": threadpoolctl.__version__}


def dump(path: Path, doc):
    with path.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(doc, stream, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


def selection(train, valid):
    runs, chosen = [], {}
    pi = prior(train.labels)
    for name, base in grid():
        start = perf_counter()
        prob = fit_predict(train, valid, base)["mean"]
        elapsed = perf_counter() - start
        for tilt in ((0.0,) if name in {"majority", "repeat"} else (0.0, .5, 1.0)):
            config = replace(base, tilt=tilt)
            pred, loss = ev.outcomes(valid, prob, pi, config, name == "repeat")
            result = {"name": name, "config": asdict(config), "fit_and_infer_seconds": elapsed,
                      **ev.scalar(valid, pred, loss)}
            runs.append(result)
            if name not in chosen or result["macro_f1"] > chosen[name]["macro_f1"]:
                chosen[name] = result
    best = max((k for k in chosen if k != "prefix"), key=lambda k: chosen[k]["macro_f1"])
    for method, row in chosen.items():
        print("valid", method, f"{row['macro_f1']:.5f}", f"{row['accuracy']:.5f}", flush=True)
    return {"grid": runs, "chosen": chosen, "strongest_baseline": best,
            "train_n": len(train.labels), "valid_n": len(valid.labels),
            "train_support": np.bincount(train.labels).tolist(), "valid_support": np.bincount(valid.labels).tolist()}


def validate_selection(doc):
    if doc["code_lf_sha256"] != frozen_files():
        raise ValueError("Model or protocol changed after selection. Run a new development experiment.")
    if doc["split_sha256"] != DIGESTS:
        raise ValueError("Mismatched dataset digests")
    expected = [(name, asdict(replace(c, tilt=t))) for name, c in grid()
                for t in ((0.0,) if name in {"majority", "repeat"} else (0.0, .5, 1.0))]
    if [(line["name"], line["config"]) for line in doc["grid"]] != expected:
        raise ValueError("Grid differs from the frozen protocol")
    if not all(0 <= row[metric] <= 1 for row in doc["grid"] for metric in ("macro_f1", "accuracy")):
        raise ValueError("Invalid validation metrics")
    winners = {name: max((r for r in doc["grid"] if r["name"] == name), key=lambda r: r["macro_f1"])
               for name, _ in expected}
    if doc["chosen"] != winners or doc["strongest_baseline"] != max(
        (k for k in winners if k != "prefix"), key=lambda k: winners[k]["macro_f1"]
    ):
        raise ValueError("Parameters were not selected strictly on validation")


def predict_all(train, sample, rows, selected):
    configs = {name: Config(**record["config"]) for name, record in selected["chosen"].items()}
    c = configs["prefix"]
    variants = {
        "without_stage": replace(c, stage=False),
        "without_gap": replace(c, gap=False),
        "without_history": replace(c, depth=0, beta=None),
        "without_style": replace(c, beta=None),
        "with_style": replace(c, beta=12),
        "without_tilt": replace(c, tilt=0.0),
        "shuffled_history": c,
        "prefix_rollout": c,
        "markov1_rollout": configs["markov1"],
    }
    roles = tuple(tuple(value >= 0 for value in row) for row in rows)
    pi = prior(train.labels)
    pred, metadata, probabilities = {}, {}, {}
    for name, config in {**configs, **variants}.items():
        start = perf_counter()
        if name.endswith("_rollout"):
            probs = {"mean": rollout(train, roles, config)}
        else:
            target = shuffled(sample) if name == "shuffled_history" else sample
            probs = fit_predict(train, target, config)
        elapsed = perf_counter() - start
        for seed, prob in probs.items():
            key = name if seed == "mean" else f"{name}_seed{seed}"
            pred[key] = ev.outcomes(sample, prob, pi, config, name == "repeat")
            probabilities[key] = prob
            metadata[key] = {"config": asdict(config), "joint_fit_and_infer_seconds": elapsed}
    return pred, metadata, probabilities


def write_traces(folder, sample, predictions):
    """Orderless per-dialogue sufficient statistics. Copy-last predictions would leak label order."""
    audits = {name: ev.audit_vectors(sample, y, loss) for name, (y, loss) in predictions.items()}
    parts = []
    for start in range(0, sample.dialogues, 65):
        part = folder / f"counts-{start//65:02d}.jsonl"
        with part.open("x", encoding="utf8", newline="\n") as stream:
            for d in range(start, min(start+65, sample.dialogues)):
                row = {"row": d, "target": np.bincount(
                    sample.labels[sample.group == d], minlength=len(NAMES)).tolist(), "predictions": {
                    name: [cubes[d].sum(0).tolist(), cubes[d].diagonal().tolist(),
                           None if nll is None else float(nll[d])]
                    for name, (cubes, nll) in audits.items()}}
                stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        parts.append({"file": part.name, "lf_sha256": sha(part.read_bytes())})
    return parts


def evaluate(train, rows, selected, output, local):
    sample = Sample.make(rows)
    predictions, metadata, probabilities = predict_all(train, sample, rows, selected)
    # Per-turn labels, raw probabilities and decisions are strictly local. Never pickle.
    with (local / "turns.npz").open("xb") as stream:
        np.savez_compressed(stream, group=sample.group, target=sample.labels,
                            **{name + "_prob": p for name, p in probabilities.items()},
                            **{name + "_class": pair[0] for name, pair in predictions.items()})
    boot, swaps = ev.weights(sample.dialogues)
    results = {}
    for name, (y, losses) in predictions.items():
        results[name] = {**metadata[name], **ev.describe(sample, y, losses, boot)}
        r = results[name]
        print("test", name, f"{r['macro_f1']:.5f}", f"{r['accuracy']:.5f}", r["nll"], flush=True)
    tests = ev.comparisons(sample, predictions, boot, swaps, selected["strongest_baseline"])
    print("primary contrasts", json.dumps(tests, indent=2))
    # Separate main summaries and stratum tables so all artifacts remain small.
    subgroups = {name: r.pop("subgroups") for name, r in results.items()}
    artifacts = write_traces(output, sample, predictions)
    dump(output / "strata.json", subgroups)
    return {"labels": list(NAMES), "test_dialogues": sample.dialogues, "test_n": len(sample.labels),
            "strongest_validation_baseline": selected["strongest_baseline"],
            "scores": results, "paired": tests, "traces": artifacts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lane", choices=["select", "test"])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--selected", type=Path)
    parser.add_argument("--local-traces", type=Path,
                        help="New local directory outside the repository, required for test only")
    args = parser.parse_args()
    if any((args.lane == "test") != (arg is not None) for arg in (args.selected, args.local_traces)):
        parser.error("Supply --selected and --local-traces only for the held-out lane")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Use a new directory to preserve earlier measurements")
    cache = local_path(args.cache)
    manifest_text = (cache / "manifest.json").read_text(encoding="utf8")
    if sha(manifest_text.encode()) != MANIFEST_LF_SHA256:
        raise ValueError("Unexpected source manifest")
    manifest = json.loads(manifest_text)
    if (manifest["source"] != URL or not manifest["seed_13_alignment_verified"]
            or any(manifest["files"][k]["git_blob"] != v[1] for k, v in SOURCES.items())
            or {k: m["structure_sha256"] for k, m in manifest["splits"].items()} != DIGESTS
            or any(manifest["cross_split_exact_duplicates"].values())):
        raise ValueError("Expected the verified, duplicate-free structural benchmark")
    args.out.mkdir(parents=True, exist_ok=True)
    start, cpu = perf_counter(), process_time()
    doc = {"start_utc": datetime.now(timezone.utc).isoformat(), "environment": environment(),
           "code_lf_sha256": frozen_files(), "split_sha256": DIGESTS}
    train = Sample.make(load_split(cache, "train"))
    with threadpoolctl.threadpool_limits(limits=1):
        if args.lane == "select":
            doc.update(selection(train, Sample.make(load_split(cache, "valid"))))
            validate_selection(doc)
            dump(args.out / "manifest.json", manifest)
            target = "selection.json"
        else:
            frozen = args.selected.read_text(encoding="utf8")
            selected = json.loads(frozen)
            validate_selection(selected)
            doc["selection_lf_sha256"] = sha(frozen.encode("utf8"))
            local = local_path(args.local_traces)
            local.mkdir(mode=0o700, parents=True, exist_ok=False)
            doc.update(evaluate(train, load_split(cache, "test"), selected, args.out, local))
            target = "report.json"
    doc["elapsed_seconds"] = perf_counter() - start
    doc["cpu_seconds"] = process_time() - cpu
    mem = psutil.Process().memory_info()
    doc["rss_at_end_bytes"] = mem.rss
    doc["process_peak_wset_bytes"] = getattr(mem, "peak_wset", None)
    dump(args.out / target, doc)


if __name__ == "__main__":
    main()
