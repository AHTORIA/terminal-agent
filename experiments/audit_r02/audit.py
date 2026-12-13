"""Re-score frozen R02 panels and challenge the source-selection explanation.

Pure standard library. No encoder, application, network or main scorer imports.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from checks import read, sources
from rules import controls, decide, validate


def cutoff(pairs, gold, indices):
    """Choose a maximum gap. At equal accuracy keep the smaller acceptance region."""
    gain = Counter()
    for i in indices:
        choice, value = pairs[i]
        if value is not None:
            gain[value] += int(choice == gold[i]) - int(gold[i] is None)
    best_score = current = 0
    best = -1.0  # A nonnegative gap never passes this cutoff.
    for value in sorted(gain):
        current += gain[value]
        if current > best_score:
            best_score, best = current, value
    return best


def gap_thresholds(out, gold, groups, values, diagnostics):
    """Use the supplied fold ID only for evaluation splits, never as a predictor."""
    rows = [(choices["filter"], details["gap"]) for choices, details in zip(values, diagnostics, strict=True)]
    full = cutoff(rows, gold, range(len(gold)))
    other = {g: cutoff(rows, gold, [i for i, k in enumerate(groups) if k != g]) for g in sorted(set(groups))}
    for i, (pred, value) in enumerate(rows):
        out[i]["gap_all_hindsight"] = pred if value is not None and value <= full else None
        out[i]["gap_leave_type_out"] = pred if value is not None and value <= other[groups[i]] else None
    return dict(all_hindsight=full, leave_type_out=other)


def eligibility_audit(gold, diag, groups, xs):
    removed = Counter()
    out = Counter()
    scalar_fields = ("n_candidates", "n_components", "max_component", "depth")
    pools = {key: Counter() for key in scalar_fields}
    for i, (g, d) in enumerate(zip(gold, diag, strict=True)):
        for k in scalar_fields:
            pools[k][d[k]] += 1
        for key in ("eligible", "linked"):
            pools.setdefault("n_" + key, Counter())[len(d[key])] += 1
        out["ties_at_top"] += d["tie"]
        out["ties_at_filter"] += d["ties_at_filter"]
        out["leader_incident"] += d["head_incident"]
        out["question_recognized_historical"] += xs[i].historical
        out["zero_eligible"] += not d["eligible"]
        out["empty_gold_with_link"] += g is None and bool(d["incident"])
        out["gold_incident"] += g in d["incident"]
        out["gold_eligible_and_incident"] += g in d["linked"]
        out["single_eligible_incident_is_gold"] += len(d["linked"]) == 1 and g in d["linked"]
        out["empty_gold_with_eligible"] += g is None and bool(d["eligible"])
        out["multiple_components"] += d["n_components"] > 1
        if g is None:
            continue
        out["positive_gold_excluded"] += g not in d["eligible"]
        out["positive_gold_eligible"] += g in d["eligible"]
        out["gold_allowed_if_always_current"] += g not in d["expired"] | d["old"]
        out["gold_allowed_if_always_past"] += (
            g in d["old"] or g not in d["incident"] | d["expired"])
        out["gold_restorable_by_switching_intent"] += g not in d["eligible"] and (
            g in d["old"] or g not in d["old"] | d["expired"])
        if g not in d["eligible"]:
            removed[groups[i]] += 1
            out["excluded_expired"] += g in d["expired"]
            out["excluded_old"] += g in d["old"]
            out["excluded_expired_and_old"] += g in d["expired"] & d["old"]
    return dict(counts=dict(out), excluded_by_category=dict(removed),
                histograms={k: {str(n): c for n, c in sorted(v.items())} for k, v in pools.items()})


def summarize(preds, reference, gold, diag, cases, rows):
    counters = Counter()
    changes = Counter()
    categories = Counter()
    for i, (p, f, g, d, case, row) in enumerate(zip(preds, reference, gold, diag, cases, rows, strict=True)):
        success = p == g
        positive = g is not None
        key = None if p is None else row["ids"][p]
        # Check ID equality independently of the index-level decision.
        validate(success == (([key] if key is not None else []) == case["ground_truth"]), "ID mismatch")
        counters["correct"] += success
        counters["positive_correct"] += success and positive
        counters["positive_missed"] += positive and p is None
        counters["positive_wrong_id"] += positive and p is not None and not success
        counters["empty_disclosure"] += not positive and p is not None
        counters["ineligible_predictions"] += p is not None and p not in d["eligible"]
        counters["superseded_decoy"] += not success and key in case["superseded_decoys"]
        counters["expired_decoy"] += not success and key in case["expired_decoys"]
        counters["stale_decoy"] += not success and (
            key in case["superseded_decoys"] or key in case["expired_decoys"])
        changes["different"] += p != f
        changes["multi_component_differences"] += p != f and d["n_components"] > 1
        changes["wins"] += success and f != g
        changes["losses"] += not success and f == g
        categories[case["subcategory"]] += int(success) - int(f == g)
    changes["ties"] = len(gold) - changes["wins"] - changes["losses"]
    changes["delta_hits"] = changes["wins"] - changes["losses"]
    changes["delta_by_type"] = {k: v for k, v in categories.items() if v}
    return dict(**counters, versus_family=dict(changes))


def verify_core(core, panels, setting, primary):
    suffix = {"default": "", "current_only": "/current_only", "no_expiry": "/no_expiry",
              "no_links": "/no_edges"}[setting]
    verified = 0
    for name in (["raw"] if not suffix else []) + ["filter", "stop", "family"]:
        official = primary["methods"]["ce/" + name + suffix]
        validate(official["n"] == len(panels), "N mismatch")
        for k, value in core[name].items():
            if k in {"ineligible_predictions", "versus_family"}:
                continue
            validate(official[k] == value, f"Main R02 disagreement at {setting} {name} {k}")
        verified += 1
    return verified


def check_absolute_thresholds(targets, groups, decisions, xs, primary):
    """Express higher-is-better logit cutoffs as upper bounds on the negative logit."""
    verified = 0
    for name in ("filter", "family", "stop"):
        options = [(d[name], -x.logits[d[name]] if d[name] is not None else None)
                   for d, x in zip(decisions, xs, strict=True)]
        # Shift by a common positive constant so -1 again denotes abstain-all.
        floor = min(s for _, s in options if s is not None)
        nonneg = [(p, s - floor if s is not None else None) for p, s in options]
        for block, expected in primary["cuts"]["ce/" + name].items():
            train = [i for i, g in enumerate(groups) if g != block]
            cutoff_value = cutoff(nonneg, targets, train)
            observed = -(cutoff_value + floor) if cutoff_value >= 0 else 1e30
            validate(abs(observed - expected) < 1e-10, "Absolute CE threshold disagreement")
            verified += 1
    return verified


def evaluate(cases, xs, rows, primary):
    targets = [r["ids"].index(c["ground_truth"][0]) if c["ground_truth"] else None
               for r, c in zip(rows, cases, strict=True)]
    groups = [case["subcategory"] for case in cases]
    output = {}
    comparisons = 0
    for setting in ("default", "current_only", "no_links", "no_expiry"):
        choices, details = zip(*(decide(x, setting) for x in xs), strict=True)
        if setting == "default":
            output["eligibility"] = eligibility_audit(targets, details, groups, xs)
            output["cutoffs"] = gap_thresholds(choices, targets, groups, choices, details)
            output["verified_original_thresholds"] = check_absolute_thresholds(
                targets, groups, choices, xs, primary)
        preds = {method: [row[method] for row in choices] for method in choices[0]}
        scored = {name: summarize(values, preds["family"], targets, details, cases, rows)
                  for name, values in preds.items()}
        comparisons += verify_core(scored, rows, setting, primary)
        if setting == "default":
            output[setting] = scored
        else:
            output[setting] = {
                name: {k: result[k] for k in ("correct", "positive_correct", "empty_disclosure")}
                for name, result in scored.items()}
    output["verified_original_policy_panels"] = comparisons
    return output


def workflow(data, run):
    cases, generations, panels, original, metadata = sources(HERE, data, run)
    results = {"diagnostic_only": True, "synthetic_controls": controls(), "metadata": metadata, "seeds": {}}
    for seed, (inputs, missing) in generations.items():
        rows = [p for p in panels if p["seed"] == seed]
        part = evaluate(cases, inputs, rows, original[str(seed)])
        part["external_links"] = missing
        results["seeds"][str(seed)] = part
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--emit", action="store_true", help="Write an initial record only. Never overwrite.")
    args = parser.parse_args()
    results = workflow(args.data, args.run)
    out = HERE / "audit.json"
    if args.emit:
        with out.open("x", encoding="utf8", newline="\n") as f:
            json.dump(results, f, allow_nan=False, indent=2, sort_keys=True)
            f.write("\n")
    validate(results == read(out), "Archived diagnostic differs from recomputation")
    for seed, summary in results["seeds"].items():
        print(seed, "verified", summary["verified_original_policy_panels"], "policy panels and",
              summary["verified_original_thresholds"], "CE thresholds")
        for name in ("filter", "stop", "family", "linked_bucket", "prefer_top3", "gap_leave_type_out"):
            d = summary["default"][name]
            print(name, d["correct"], d["positive_correct"], d["empty_disclosure"],
                  "different from family", d["versus_family"]["different"])


if __name__ == "__main__":
    main()
