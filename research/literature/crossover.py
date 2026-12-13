"""Explore coverage/accuracy reversals in existing public paired answer-model caches.

No model is started and no API is called. By default this fetches fixed, public
JSON files from GitHub. --local-root reads the same bytes from a checkout.
"""
from __future__ import annotations

import argparse
import json
import platform
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from validmem_audit import DRAWS, HERE, REPRO, SEED, by_id, check, counts, obtain, paired_ci, read


def key_for_case(item, row):
    positive = set(item["ground_truth"])
    negative = set(item["expired_decoys"] + item["superseded_decoys"])
    a = set(row["configs"]["A"]["retrieved"])
    d = set(row["configs"]["D"]["retrieved"])
    check(positive <= a, "Reference cache changed: A does not contain all annotated positive evidence")
    check(not (negative & positive), "Source marked both positive and negative")
    if not positive:
        return "1_no_positive"
    if positive - d:
        return "2_lost_positive"
    if (a & negative) and not (d & negative):
        return "3_cleaned_with_coverage"
    return "4_other_covered"


def summarize(ids, by_model, reference, cases):
    n_models = len(by_model)
    total = len(cases) * n_models
    per_model = {}
    differences = defaultdict(int)
    for name, pairs in by_model.items():
        selected = [pairs[k] for k in ids]
        wins = losses = 0
        for key, (a, d) in zip(ids, selected):
            differences[key] += int(d) - int(a)
            wins += d > a
            losses += d < a
        per_model[name] = {
            "A_correct": sum(a for a, _ in selected),
            "D_correct": sum(d for _, d in selected),
            "wins": wins, "losses": losses,
            "difference_pp": round(100 * (wins - losses) / len(ids), 5),
        }
    subcats = defaultdict(list)
    for k in ids:
        subcats[cases[k]["subcategory"]].append(k)
    subcat_sums = [(sum(differences[k] for k in group), len(group) * n_models) for group in subcats.values()]
    histogram = Counter(differences.values())
    return {
        "n_cases": len(ids), "n_models": n_models, "per_model": per_model,
        "average_change_pp": round(100 * sum(differences.values()) / (len(ids) * n_models), 5),
        "contribution_to_all_pp": round(100 * sum(differences.values()) / total, 5),
        "n_models_positive": sum(value["difference_pp"] > 0 for value in per_model.values()),
        "n_models_negative": sum(value["difference_pp"] < 0 for value in per_model.values()),
        "change_in_number_of_models_correct": dict(sorted(histogram.items())),
        "resample_questions": paired_ci([(differences[k], n_models) for k in ids]),
        "resample_subcategories": paired_ci(subcat_sums),
        "reference_only": {
            "n_A": sum(reference[k][0] for k in ids),
            "n_D": sum(reference[k][1] for k in ids),
        },
    }


def part_c(root, cases, archive):
    graphiti = read(root / "results/graphiti/graphiti_validmem_partC.json")
    g = by_id(graphiti["per_case"])
    check(not graphiti["partial"] and set(g) == {k for k, v in cases.items() if v["part"] == "C"}, "Part C IDs")
    check(all(g[k]["subcategory"] == cases[k]["subcategory"] for k in g), "Part C labels differ")
    result = {}
    for historical in (False, True):
        ids = [k for k in sorted(g) if (cases[k]["subcategory"] == "historical_query") == historical]
        group = "historical" if historical else "current"
        success = sum(bool(g[k]["correct"]) for k in ids)
        check(success == graphiti["by_intent"][group]["correct"], "Graphiti split mismatch")
        result[group] = {
            "Graphiti": counts(success, len(ids)),
            "D": counts(sum(archive[k]["configs"]["D"]["correct"] for k in ids), len(ids)),
            "E": counts(sum(archive[k]["E_ok"] for k in ids), len(ids)),
        }
    return result


def evaluate(root):
    cases = by_id(read(root / "data/validmem/validmem.json")["cases"])
    archive = by_id(read(root / REPRO / "inputs/validmem_eval_v1_1_per_case.json")["per_case"])
    aligned = by_id(read(root / "results/validmem/validmem_eval_v1_1_per_case.json")["per_case"])
    check(set(archive) == set(cases) and aligned == archive, "Mismatch between upstream archives")
    groups = defaultdict(list)
    reference = {}
    for k in sorted(cases):
        groups[key_for_case(cases[k], archive[k])].append(k)
        reference[k] = tuple(int(archive[k]["configs"][v]["correct"]) for v in ("A", "D"))
    check(sum(map(len, groups.values())) == 466, "Missing cases")
    pairs = {}
    checks = {}
    for path in sorted((root / "results/spot_check").glob("spot_check_validmem_*_full_v1_1.json")):
        sheet = read(path)
        model = sheet["model"]
        check(model not in pairs and len(sheet["per_case"]) == sheet["n"] == 466, "Missing/repeated model")
        check(sheet["version"] == "v1.1" and sheet["judge"] == "gpt-4o-mini (old)", "Version or judge mismatch")
        rows = by_id(sheet["per_case"])
        check(set(rows) == set(cases), "ID mismatch")
        for k, v in rows.items():
            check(all(v[f] == cases[k][f] for f in ("part", "subcategory")), "Grouping mismatch")
            check(all(v[f + "_correct"] in (0, 1) for f in ("A", "D")), "Non-binary score")
        checks[model] = {
            "inconsistent_old_pairs": sum(
                (v["A_old_correct"], v["D_old_correct"]) != reference[k] for k, v in rows.items()
            ),
            "n": len(rows), "judge": sheet["judge"],
        }
        pairs[model] = {k: (int(v["A_correct"]), int(v["D_correct"])) for k, v in rows.items()}
    check(len(pairs) == 8, "Unexpected number of full cross-model archives")
    report = {g: summarize(keys, pairs, reference, cases) for g, keys in sorted(groups.items())}
    full = summarize(sorted(cases), pairs, reference, cases)
    summed = sum(row["contribution_to_all_pp"] for row in report.values())
    check(abs(full["average_change_pp"] - summed) < 0.00005, "Failed decomposition identity")
    return {
        "agreement_checks": checks, "all": full, "groups": report,
        "part_C_separate_audit": part_c(root, cases, archive),
        "seed": SEED, "bootstrap_replicates": DRAWS,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--local-root", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new file")
    start = time.perf_counter()
    now = datetime.now(timezone.utc).isoformat()
    lock = read(HERE / "crossover_lock.json")
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp).resolve()
        manifest = obtain(lock, root, args.local_root.resolve() if args.local_root else None, False)
        result = evaluate(root)
    record = {
        "source": lock["upstream"], "commit": lock["commit"],
        "scope": "exploratory secondary analysis of public paired labels, not new model runs",
        "started_utc": now, "seconds": round(time.perf_counter() - start, 3),
        "python": platform.python_version(), "model_calls": 0,
        "input_sha256": manifest, "results": result,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    for name, section in {"all": result["all"], **result["groups"]}.items():
        print(name, section["n_cases"], section["average_change_pp"], section["contribution_to_all_pp"])


if __name__ == "__main__":
    main()
