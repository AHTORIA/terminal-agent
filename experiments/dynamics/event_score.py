"""R10. Split-aware controls, changes, six-scenario stress and uncertainty by attribute."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import statistics
import sys

from event_data import KINDS, crossed, decode
from event_panels import attributes, config, contexts, digest, read, save
from event_method import (CONTROLS, CORE, METHODS, action_inputs, encode, fit,
                          literal, result, tree_result)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paired import paired


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def contract():
    here = Path(__file__).resolve().parent
    return {p.name: sha(p) for p in (CORE, Path(__file__), here / "event_method.py", here / "R10.md",
                                     here / "SPLIT.md", here.parent / "paired.py")}


def digestual(view):
    controls, paths = view
    return [controls["first"], *[list(paths[m]) for m in METHODS]]


def calibrate(views, labels):
    totals = Counter(l.kind for l in labels)
    if sorted(totals) != sorted(KINDS) or len(set(totals.values())) != 1:
        raise ValueError("Requires the balanced original table")
    first = [v[0]["first"] for v in views]
    target = [l.correct for l in labels]
    stable = [l.kind == KINDS[0] for l in labels]
    return {m: fit(first, [v[1][m] for v in views], target, stable) for m in METHODS}


def predict(view, tuned, *, test_runtime=False):
    controls, paths = view
    original = controls["first"]
    out = dict(controls)
    for m in METHODS:
        for version, suffix in (("constrained", ""), ("free", "/free"), ("zero", "/zero")):
            t = tuned[m][version]["tau"]
            choice = result(original, paths[m], t)
            if test_runtime and m == "robust" and not suffix and tree_result(original, paths[m], t)[0] != choice:
                raise ValueError("Disagreement between runtime tree and exact binary reduction")
            out[m + suffix] = choice
    return out


def statistics_of(values):
    return dict(n=len(values), correct=sum(values), accuracy=statistics.mean(values) if values else None)


def clustered(a, b, blocks):
    report = paired(a, b, blocks)
    # A row-wise sign test treats filler and order changes as new independent events.
    report.pop("row_sign")
    return report


def contrasts(outcomes, blocks):
    main = outcomes["robust"]
    comparisons = ["neutral", "mean", "anchored", "raw_neutral", "raw_anchored",
                   "raw_unanimous", "strongest", "first", "last_literal", "reverse"]
    return {other: clustered(main, outcomes[other], blocks) for other in comparisons}


def six_cell(root, split, unlock, signals, tuned):
    outcome = defaultdict(list)
    attr_blocks, missing = [], []
    parts = {s: defaultdict(list) for s in ("retention", "update", "reinforcement", "four_event_cells")}
    for attr, cells, info in crossed(root, split, unlock):
        if not cells:
            missing.append([attr, *info])
            continue
        if len(cells) != 6 or len({(x.topic, x.actions) for x, _ in cells}) != 1:
            raise ValueError("Not a six-cell unit")
        successes = defaultdict(list)
        for i, (task, correct) in enumerate(cells):
            view = action_inputs(task, signals)
            guesses = predict(view, tuned, test_runtime=True)
            for m, selected in guesses.items():
                successes[m].append(int(selected == correct))
                relation = "retention" if i % 3 == 0 else "reinforcement" if i // 3 == correct else "update"
                parts[relation][m].append(int(selected == correct))
        for m, flags in successes.items():
            outcome[m].append(int(all(flags)))
            parts["four_event_cells"][m].append(int(all(flags[j] for j in (1, 2, 4, 5))))
        attr_blocks.append(attr)
    if not attr_blocks:
        raise ValueError("No reversible action comparison")
    return dict(crossed_sets=len(attr_blocks), items=6*len(attr_blocks), missing=missing,
                methods={k: statistics_of(v) for k, v in outcome.items()},
                subgroups={k: {m: statistics_of(values) for m, values in d.items()} for k, d in parts.items()},
                robust_minus=contrasts(outcome, attr_blocks),
                units_by_attribute=dict(Counter(attr_blocks)))


def report(labels, predictions):
    correctness = {m: [int(l.correct == r[m]) for l, r in zip(labels, predictions, strict=True)]
                   for m in predictions[0]}
    who = [l.attribute for l in labels]
    details = {"all": dict(methods={m: statistics_of(v) for m, v in correctness.items()},
                           robust_minus=contrasts(correctness, who))}
    subgroups = {"default": [i for i, l in enumerate(labels) if l.author_default]}
    for name, feature in (("condition", lambda l: l.kind), ("turns", lambda l: l.length),
                          ("position", lambda l: l.position), ("frame", lambda l: l.frame),
                          ("attribute", lambda l: l.attribute)):
        for i, label in enumerate(labels):
            subgroups.setdefault(f"{name}-{feature(label)}", []).append(i)
    for group, indices in subgroups.items():
        subset = {m: [v[i] for i in indices] for m, v in correctness.items()}
        details[group] = dict(methods={m: statistics_of(v) for m, v in subset.items()})
        if group.startswith("condition-") or group == "default":
            details[group].update(robust_minus=contrasts(subset, [who[i] for i in indices]))
    changed = []
    for l, p in zip(labels, predictions, strict=True):
        if l.kind == KINDS[0]:
            changed.append({m: int(x != p["first"]) for m, x in p.items()})
    details["T0_flip"] = {m: statistics_of([r[m] for r in changed]) for m in changed[0]}
    return details


def main():
    from types import SimpleNamespace
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--release-holdout", action="store_true")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("Choose a new destination")
    args.out.mkdir(exist_ok=True, parents=True)
    settings = json.loads((args.run / "settings.json").read_bytes())
    split = settings["split"]
    lock = dict(contract=contract(), nli=settings["version"], code=settings["code"],
                model=settings["model"], threads=settings["threads"])
    if split == "holdout":
        if not args.release_holdout or args.freeze is None:
            raise ValueError("Missing frozen calibration")
        receipt = json.loads(args.freeze.read_bytes())
        if receipt["lock"] != lock or receipt["split"] != "dev":
            raise ValueError("Model or policy differs from development lock")
        thresholds = receipt["tuned"]
    elif split != "dev" or args.freeze or args.release_holdout:
        raise ValueError("Invalid calibration arguments")
    pair_inputs = contexts(args.data, split, args.release_holdout)
    values, cost = read(args.run, pair_inputs, config(split, pair_inputs, settings["model"], settings["threads"]))
    examples = list(decode(args.data, split, args.release_holdout))
    controlled = list(crossed(args.data, split, args.release_holdout))
    slots = {slot for task, _ in examples for slot in attributes(task)}
    slots.update(slot for _, cells, _ in controlled for task, _ in cells or () for slot in attributes(task))
    signals = {slot: encode(values, *slot) for slot in slots}
    views = [action_inputs(x, signals) for x, _ in examples]
    labels = [SimpleNamespace(**asdict(l), length=len(x.turns)) for x, l in examples]
    if split == "dev":
        thresholds = calibrate(views, labels)
        receipt = dict(lock=lock, split="dev", tuned=thresholds, calibration_inputs=digest([digestual(v) for v in views]))
        save(args.out / "calibration.json", receipt)
    predictions = [predict(v, thresholds, test_runtime=True) for v in views]
    # The synthetic acknowledgement diagnostic is scored separately. It is never
    # passed to a method, never used for fitting, and not defined for our new crossings.
    for l, pred in zip(labels, predictions, strict=True):
        pred["assistant_artifact"] = pred["first"] ^ l.method_control
    table = report(labels, predictions)
    if split == "dev":
        for m in METHODS:
            for tag, suffix in (("constrained", ""), ("zero", "/zero"), ("free", "/free")):
                if (thresholds[m][tag]["correct"] != table["all"]["methods"][m + suffix]["correct"]
                        or thresholds[m][tag]["flips"] != table["T0_flip"][m + suffix]["correct"]):
                    raise ValueError("Replay disagrees with threshold optimizer")
    six = six_cell(args.data, split, args.release_holdout, signals, thresholds)
    # Numeric file stays outside Git. Grouped grades are sufficient for the paper.
    actual = [dict(i=l.index, methods={m: int(choice == l.correct) for m, choice in pred.items()})
              for l, pred in zip(labels, predictions, strict=True)]
    save(args.out / "numeric.json", actual)
    n_text = sum(len(x.turns) for x, _ in examples)
    ambiguous = sum(literal(x.turns[0], x.actions) is None for x, _ in examples)
    evidence = dict(model=settings["model"], split=split, lock=lock, calibration=digest(receipt), n=len(examples),
                    reads=cost, repeated_logical_upper=n_text * 6 + len(examples)*6,
                    slots=len(slots), start_ambiguous=ambiguous,
                    panel_hash=sha(args.run / "done.json"), numeric_sha=sha(args.out / "numeric.json"),
                    original=table, stress=six)
    save(args.out / "summary.json", evidence)
    for m in ("first", "assistant_artifact", "raw_neutral", "neutral", "anchored", "mean", "robust"):
        print(m, *(table[k]["methods"][m]["correct"] for k in ["all", *("condition-"+s for s in KINDS)]),
              six["methods"].get(m, {}).get("correct"), thresholds.get(m, {}).get("constrained"))


if __name__ == "__main__":
    main()
