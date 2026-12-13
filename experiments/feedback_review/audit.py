"""Run offline hand tests and optionally check seven previously generated summaries."""
import argparse
import json
from pathlib import Path

from verify import api, causal_prefix, enumerate_laws, hashes, replay_edits
from stress import adaptive, matched_graph, metrics, repeat_baseline, same_action, underflow


def summaries(root):
    allowed = ("r16-dev", "r16-external", "r16-validation", "r17-dev",
               "r17-external", "r17-validation", "r17-bias-dev")
    output, contrasts = {}, {}
    for split in allowed:
        # Only aggregate JSON. Never import generators or follow registry entries in a summary.
        path = root / split / "summary.json"
        record = json.loads(path.read_bytes())
        out = {"people": record["people"], "metrics": {}}
        ratios = 0
        for policy, data in record["totals"].items():
            counts = data["counts"]
            for field, value in counts.items():
                if sum(part[policy]["counts"][field] for part in record["scenarios"].values()) != value:
                    raise AssertionError((split, policy, field))
            if counts["helpful"] + counts["harmful"] != counts["changed"]:
                raise AssertionError((split, policy, "edited"))
            for key, (a, b) in api.RATIOS.items():
                target = round(counts[a] / counts[b], 7) if counts[b] else None
                if target != data[key]:
                    raise AssertionError((split, policy, key))
                ratios += 1
            if policy in ("joint", "independent", "latest", "point34", "joint_delete", "joint_repair",
                          "soft_vote", "G", "G_independent", "H", "mix", "mix_independent",
                          "H_independent", "centered", "r17x_gls"):
                out["metrics"][policy] = [data["match"], counts["changed"], data["harm_per_day"], data["delay"]]
        out["absence_slots"] = next(iter(record["totals"].values()))["counts"]["absence"]
        out["ratios_checked"] = ratios
        output[split] = out
        if split.endswith("-validation"):
            contrasts[split] = {k: item["match"] for k, item in record["comparisons"].items()
                                if k in ("joint-independent", "joint_delete-point34", "mix-G", "mix-r17x_gls")}
    for panel in ("dev", "external", "validation"):
        old, newer = (output[f"r{v}-{panel}"]["metrics"] for v in (16, 17))
        if old["joint"] != newer["G"] or old["independent"] != newer["G_independent"]:
            raise AssertionError(("Mismatched G across summaries", panel))
    return {"columns": ["match", "changed", "harm_per_day", "delay"],
            "aggregates": output, "provided_match_contrasts": contrasts}


def run():
    return {"scope": "Only hand constructions, no generator or evaluation dataset",
            "sha256_lf": hashes(), "laws": enumerate_laws(), "edits": replay_edits(),
            "prefix": causal_prefix(), "static_underflow": underflow(), "diagnostic": adaptive(),
            "same_action": same_action(), "metrics": metrics(), "matched_graph": matched_graph(),
            "cue_repetition": repeat_baseline()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    revision = parser.add_mutually_exclusive_group()
    revision.add_argument("--original", action="store_true", help="Read five files from a774d724")
    revision.add_argument("--repaired", action="store_true", help="Read five files from d0295f81")
    parser.add_argument("--summaries", type=Path, help="Only check the seven named development aggregates")
    parser.add_argument("--check", type=Path, help="Compare with a saved aggregate instead of printing")
    args = parser.parse_args()
    result = summaries(args.summaries) if args.summaries else run()
    if args.check:
        if json.loads(args.check.read_bytes()) != result:
            raise SystemExit("Review aggregate differs. Check source hashes and interpreter.")
        print("Verified", args.check.name)
    else:
        print(json.dumps(result, ensure_ascii=True, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
