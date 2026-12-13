"""Paired evaluation of R04 selections with all failures and all original denominators."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from local_endpoint import file_sha
from pair_rank import predict
from paired import paired
from public_data import groups
from protocol_metrics import evaluate, summary


def read_run(root):
    done = json.loads((root / "complete.json").read_text())
    got, panels, totals = {}, {}, Counter()
    for file in sorted(root.glob("part-*.json")):
        payload = json.loads(file.read_text(encoding="utf8"))
        if not payload["panels"] or set(payload["panels"]) & set(panels):
            raise ValueError("Duplicate or missing panel")
        if file.stem != f"part-{len(panels):05d}":
            raise ValueError("Unexpected part ordering")
        totals.update(payload["meta"])
        panels.update(payload["panels"])
        got[file.name] = file_sha(file)
    if totals != done["meta"] or len(panels) != totals["queries"]:
        raise ValueError("Coverage mismatch")
    if done["settings"]["implementation"]["pair_rank.py"] != file_sha(Path(__file__).with_name("pair_rank.py")):
        raise ValueError("Prediction policy changed")
    predictions = defaultdict(dict)
    for k, panel in panels.items():
        for name, chosen in predict(panel).items():
            predictions[name][k] = chosen
    return done, got, predictions


def compare(values, keys, blocks):
    outcome = values["bounded"]
    return {m: paired([outcome[i] for i in keys], [row[i] for i in keys], [blocks[i] for i in keys])
            for m, row in values.items() if m != "bounded"}


def check_locomo(data, predictions):
    goals = {g.key: g for _, _, gold in groups("locomo", data) for g in gold}
    if any(goals.keys() != table.keys() for table in predictions.values()):
        raise ValueError("Missing LoCoMo predictions")
    by_method = {m: {key: evaluate(goals[key], row, locomo=True, ks=(1, 5)) for key, row in table.items()}
                 for m, table in predictions.items()}
    included = {k: t for k, t in goals.items() if t.evidence and not t.abstain}
    subsets = {
        "all": list(included),
        "one": [k for k, t in included.items() if len(t.evidence) == 1],
        "multiple": [k for k, t in included.items() if len(t.evidence) > 1],
        "within_capacity": [k for k, t in included.items() if 1 < len(t.evidence) <= 5],
        "intact": [k for k, t in included.items() if not set(t.evidence) - set(t.identifiers)],
        **{f"kind{j}": [k for k, t in included.items() if t.kind == str(j)] for j in range(1, 5)},
    }
    block = {k: t.block for k, t in included.items()}
    main = {}
    for subset, keys in subsets.items():
        main[subset] = {m: summary([row[k] for k in keys]) for m, row in by_method.items()}
    contrasts = {}
    for subset, field in [("multiple", "all5"), ("all", "recall5"), ("one", "all5")]:
        values = {m: {k: row[k][field] for k in included} for m, row in by_method.items()}
        contrasts[subset] = compare(values, subsets[subset], block)
    return dict(metrics=main, bounded_minus=contrasts)


def check_esm(data, predictions, split, unlock):
    sys.path.insert(0, str(Path(__file__).resolve().parent / "esmemeval"))
    from esm_data import iter_public, read_cache
    import esm_score
    labels = read_cache(data, split, "annotations", unlock=unlock)
    lengths = {k: len(h) for k, _, h, _ in iter_public(data, split, unlock=unlock)}
    estimates = {m: esm_score.evaluate(labels, table, lengths) for m, table in predictions.items()}
    keys = [k for k, t in labels.items() if t["kind"] != "abstention"]
    blocks = {k: labels[k]["actor"] for k in keys}
    effects = {}
    for task in ("all_positive", "all_sources", "fully_visible"):
        vals = {}
        subset = [k for k in keys if task != "fully_visible" or (labels[k]["indices"] and not labels[k]["invalid"])]
        for m, pred in predictions.items():
            vals[m] = {}
            for k in subset:
                size = labels[k]["unique_count"]
                hits = len(set(pred[k]) & set(labels[k]["indices"]))
                vals[m][k] = int(0 < hits == size) if task == "all_sources" else (hits / size if size else 0.)
        effects[task] = compare(vals, subset, blocks)
    return dict(metrics=estimates, bounded_minus=effects)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("run", "out", "data"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--release-holdout", action="store_true")
    args = parser.parse_args()
    done, hashes, predictions = read_run(args.run)
    track = done["settings"]["track"]
    if track == "locomo":
        report = check_locomo(args.data, predictions)
    else:
        report = check_esm(args.data, predictions, track[4:], args.release_holdout)
    report.update(run=done, score_sha=file_sha(__file__), parts=hashes)
    report["selection_changes_from_expanded"] = {
        m: sum(set(v[k]) != set(predictions["expanded"][k]) for k in v) for m, v in predictions.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise ValueError("Use an empty output directory")
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    (args.out / "predictions.json").write_text(json.dumps(predictions, separators=(",", ":")) + "\n",
                                              encoding="utf8")
    print(track, report["selection_changes_from_expanded"])
    for k, contrasts in report["bounded_minus"].items():
        print(k, "minus expanded", contrasts["expanded"]["delta"], contrasts["expanded"]["ci95"])


if __name__ == "__main__":
    main()
