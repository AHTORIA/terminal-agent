"""Development-only decision accuracy and diagnostics. No training or model calls."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mempabench as mp
from baselines import evidence, feedback, rollout

DEV = "user_a"
JUDGE = "llm__google_gemini-3.8-flash"
ARCHIVED = re.compile(
    r"round_1/(?:judge_input/(?:pre|fin)_\d{2}/ix_selection\.json|"
    r"judge_output/llm__google_gemini-3\.8-flash/(?:pre|fin)_\d{2}\.json|"
    r"metrics/llm__google_gemini-3\.8-flash\.json)")


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def official(root, labels):
    """Cross-check the published actions and per-slot judge decisions after inference."""
    items = mp._records(root, DEV, ARCHIVED)
    settings = []
    for uid, (context, attribute, target) in zip(mp.PROBE_IDS, labels, strict=True):
        selection = json.loads(items[f"round_1/judge_input/{uid}/ix_selection.json"])
        decision = json.loads(items[f"round_1/judge_output/{JUDGE}/{uid}.json"])["ix_face"]
        chosen = selection["selected_setting"]
        mp._check(selection["target_attribute"] == attribute and selection["context"] == context
                  and chosen == decision["pa_setting"] and target == decision["gt_setting"]
                  and (chosen == target) == decision["exact_match"], "Official per-slot mismatch")
        settings.append(chosen)
    original = json.loads(items[f"round_1/metrics/{JUDGE}.json"])
    result = mp._compute(labels, settings)
    mp._check(original["E1_consistency"]["ix_mean"] == result["psa"] and
              original["E3_cross_scenario"]["consistency"]["ix_mean"] == result["auxiliary"]["e3_cellwise"]
              and original["E4_pet"]["ix_mean"] == result["auxiliary"]["e4_cellwise"],
              "Official code aggregation mismatch")
    return dict(archived_PA_not_matched_baseline=result, checked_slots=len(labels),
                original_e1_e3_e4_cellwise_recovered=True, digest=digest(settings))


def uniform(labels):
    """Expected hit rate of independent uniform decisions, conditional on candidates."""
    finals = {(c, a): s for c, a, s in labels[5:]}
    different = [a for a in mp.SETTINGS if finals["work", a] != finals["personal", a]]
    return dict(psa=statistics.mean(1 / len(mp.SETTINGS[a]) for c, a in finals),
                cs=statistics.mean(1 / len(mp.SETTINGS[a]) ** 2 for a in different) if different else None,
                pet=statistics.mean(1 / len(mp.SETTINGS[a]) ** 2 for c, a, s in labels[:5]))


def shape(data):
    values = sorted(data)
    return dict(n=len(values), total=sum(values), min=values[0], median=statistics.median(values),
                p95=values[(95 * len(values) + 99) // 100 - 1], max=values[-1])


def dev(root):
    canonical = mp.load(root, DEV)
    history, probes = canonical
    reversed_probes = tuple(replace(p, options=p.options[::-1]) for p in probes)
    plain, plain_probes = mp.load(root, DEV, dialogue_only=True)
    mp._check(plain_probes == probes, "History ablation changed the probe")
    # No labels, evaluations or subsequent messages are passed to a policy.
    primary = rollout(history, probes)
    reversed_order = rollout(history, reversed_probes)
    ablated = rollout(plain, plain_probes)
    observations = [record for a in mp.SETTINGS for record in evidence(history, a)]
    stats = {
        "sessions": len(history), "probes": len(probes),
        "cutoffs": [p.cutoff for p in probes[:5]] + [probes[-1].cutoff],
        "messages": shape(len(s.messages) for s in history),
        "characters": shape(sum(len(m["content"]) for m in s.messages) for s in history),
        "dialogue_only_characters": shape(sum(len(m["content"]) for m in s.messages) for s in plain),
        "opening_characters": shape(len(p.opening) for p in probes),
        "environment_probes": sum(p.context == "environment_event" for p in probes),
        "actions": len(observations), "actions_with_followup": sum(bool(r.reaction) for r in observations),
        "lexical_polarity_not_ground_truth": dict(Counter(str(feedback(r.reaction)) for r in observations)),
        "same_attribute_history": shape(len(evidence(history[:p.cutoff], p.attribute)) for p in probes),
        "user_after_assistant_pairs": sum(
            prev["role"] == "assistant" and following["role"] == "user" for s in plain
            for prev, following in zip(s.messages, s.messages[1:])),
    }
    # Scoring is separate. Never tune the decisions after reading these observations.
    labels = mp._answer_index(root, DEV)
    mp._check(all(p.attribute == a for p, (_, a, _) in zip(probes, labels, strict=True)),
              "A visible action does not match the expected evaluation slot")
    reports = {}
    for name, predictions in primary.items():
        a, b = reversed_order[name], ablated[name]
        reports[name] = {
            "primary": mp._compute(labels, predictions), "reversed": mp._compute(labels, a),
            "dialogue_only": mp._compute(labels, b), "digest": digest(predictions),
            "order_changes": sum(x != y for x, y in zip(predictions, a, strict=True)),
            "dialogue_only_changes": sum(x != y for x, y in zip(predictions, b, strict=True)),
        }
    code = {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in (
        "selection.json", "baseline_plan.json", "mempabench.py", "baselines.py", "dev.py", "test_mempabench.py")}
    return dict(benchmark="R14P-MemPABench-offline-v1", scope="development only, one trajectory",
                actor=DEV, sha256=mp.HASHES[DEV], code=code, stats=stats, methods=reports,
                analytic_uniform=uniform(labels), scorer_validation=official(root, labels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--emit", action="store_true", help="Create initial report, never overwrite")
    args = parser.parse_args()
    report = dev(args.root)
    result = HERE.parents[1] / "results/r14p/development.json"
    if args.emit:
        result.parent.mkdir(parents=True, exist_ok=True)
        with result.open("x", encoding="utf8", newline="\n") as f:
            json.dump(report, f, indent=2, allow_nan=False, sort_keys=True)
            f.write("\n")
    mp._check(json.loads(result.read_bytes()) == report, "Stored development results differ")
    print(json.dumps(report["stats"]))
    print("method   PSA_hits CS_hits PET_hits pre_hits order_changes")
    for name, item in report["methods"].items():
        print(name, *[item["primary"]["counts"][m][0] for m in ("psa", "cs", "pet", "pre")],
              item["order_changes"])
    print("Recalculated original action scores", report["scorer_validation"])


if __name__ == "__main__":
    main()
