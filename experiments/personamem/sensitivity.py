"""PM1-S. Recheck scored public paired runs on 589 items. Do not change strict scoring."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from diagnostics import best, options
from pm_data import (FINGERPRINTS, REVISION, digest, load, read_plan,
                     require, write_new)
from quiz import prompt
from score import pair, ratio

METHODS = ("none", "bm25", "bge")


def check_bundle(data, plans, reference, readers):
    items, histories, labels = load(data, with_labels=True)
    plan = read_plan(plans, items, histories)
    names = sorted(readers)
    ctrl = json.loads(reference.read_text(encoding="utf8"))
    require(ctrl["revision"] == REVISION and ctrl["sha256"] == FINGERPRINTS
            and ctrl["plan_sha256"] == plan["selection_sha256"], "Wrong control")
    require(ctrl["predictions"].keys() == labels.keys(), "Partial control")
    i = ctrl["methods"].index("longest")
    predictions, alternatives = {}, {}
    for k, item in items.items():
        variants = options(item)
        alternatives[k] = variants
        answer = best(list(map(len, variants)))
        require(answer == ctrl["predictions"][k][i], "Changed longest option")
        predictions[k] = {"longest": answer}
    config = None
    hashes = {}
    for name, path in readers.items():
        obj = json.loads(path.read_text(encoding="utf8"))
        cfg = obj["configuration"]
        require(cfg["revision"] == REVISION and obj["data_sha256"] == FINGERPRINTS and
                cfg["selection_sha256"] == plan["selection_sha256"], "Wrong dataset")
        require(cfg["mode"] == "choice" and cfg["per_persona"] == 0 and tuple(cfg["methods"]) == METHODS,
                "Expected the full paired MCQ study")
        settings = {k: v for k, v in cfg.items() if k != "model_sha256"}
        require(config is None or config == settings, "Reader setup differs")
        config = settings
        require(obj["predictions"].keys() == labels.keys(), "Incomplete study")
        hashes[name] = {"model": cfg["model_sha256"], "score_lf": digest(path.read_text(encoding="utf8").encode())}
        for k, row in obj["predictions"].items():
            require(set(row) == set(METHODS) and all(x in ("a", "b", "c", "d", None) for x in row.values()),
                    "Invalid prediction")
            predictions[k].update({name + "_" + m: row[m] for m in METHODS})
        for m in METHODS:
            hits = sum(predictions[k][name + "_" + m] == item.gold for k, item in labels.items())
            require(obj["condition_scores"][m]["correct"] == ratio(hits, len(labels)), "Score mismatch")
    require(len(names) == len({h["model"] for h in hashes.values()}) == 2, "Expected two different readers")
    keys = sorted(items)
    groups = {
        "longest_is_correct": [k for k in keys if predictions[k]["longest"] == labels[k].gold],
        "longest_is_wrong": [k for k in keys if predictions[k]["longest"] != labels[k].gold],
    }
    form = {}
    for m in sorted(predictions[keys[0]]):
        equals_text = 0
        for k in keys:
            pred = predictions[k][m]
            if pred is not None and alternatives[k]["abcd".index(pred)] == alternatives[k]["abcd".index(labels[k].gold)]:
                equals_text += 1
        form[m] = {
            "strict": ratio(sum(predictions[k][m] == labels[k].gold for k in keys), len(keys)),
            "text_match_diagnostic": ratio(equals_text, len(keys)),
            "agrees_longest": ratio(sum(predictions[k][m] == predictions[k]["longest"] for k in keys), len(keys)),
            "partition_given_gold": {
                group: ratio(sum(predictions[k][m] == labels[k].gold for k in subset), len(subset))
                for group, subset in groups.items()
            },
        }
    checks = {}
    same = [k for k, q in items.items() if prompt(q, histories[q.thread], "bge", plan["selected"])
            == prompt(q, histories[q.thread], "bm25", plan["selected"])]
    comparisons = [(names[1] + "_" + m, names[0] + "_" + m) for m in METHODS]
    for name in names:
        per_person = defaultdict(list)
        bm, bg = name + "_bm25", name + "_bge"
        for k in keys:
            gold = labels[k]
            per_person[gold.persona].append(int(predictions[k][bg] == gold.gold) - int(predictions[k][bm] == gold.gold))
        net = sum(sum(x) for x in per_person.values())
        drops = [100 * (net - sum(row)) / (len(keys) - len(row)) for row in per_person.values()]
        checks[name] = {
            "bge_minus_bm25": {
                "leave_one_person_out_pp": [round(min(drops), 4), round(max(drops), 4)],
                "people_favoring_bge": sum(sum(row) > 0 for row in per_person.values()),
                "people_favoring_bm25": sum(sum(row) < 0 for row in per_person.values()),
                "people_tied": sum(sum(row) == 0 for row in per_person.values()),
                "identical_prompts": len(same),
                "different_predictions_on_identical_prompts": sum(predictions[k][bm] != predictions[k][bg] for k in same),
            },
            "success_patterns_none_bm25_bge": dict(sorted(Counter(
                "".join(str(int(predictions[k][name + "_" + m] == labels[k].gold)) for m in METHODS) for k in keys
            ).items())),
        }
        comparisons.extend((name + "_" + m, "longest") for m in METHODS)
    return {"n": len(items), "readers": hashes, "strata": form, "checks": checks,
            "paired": {m + "-minus-" + x: pair(keys, labels, predictions, m, x) for m, x in comparisons},
            "source_sha256_lf": digest(Path(__file__).read_text(encoding="utf8").encode())}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--plans", type=Path, required=True)
    cli.add_argument("--control", type=Path, required=True)
    cli.add_argument("--q15", type=Path, required=True)
    cli.add_argument("--q4", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    values = check_bundle(args.data, args.plans, args.control, {"q15": args.q15, "q4": args.q4})
    write_new(args.out, values)
    print(values["checks"])
