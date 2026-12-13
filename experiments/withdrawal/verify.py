"""Verification of published aggregates; no dataset, network, LLM, or optional modules required."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dev import DESIGN, HERE, require
from estimate import choose, contrast, correct_holm
from run import code_hashes, compact, fingerprint, freeze, pm

ROOT = HERE.parents[1] / "results" / "r13"
VARIANTS = ("verbatim", "noisy", "offpair", "ambiguous")
ACTIONS = ("withdraw", "correct")
POLICIES = ("center", "whole", "bound", "joint", "greedy", "margin", "tied", "conservative")


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def check_row(row, n, counts):
    require(row["n"] == n and row["adjacent_both"] + row["separate_both"] == row["both"], "Strata")
    for tag in ("adjacent", "separate"):
        require(0 <= row[tag + "_both"] <= counts[tag], "Stratum size")
    require(0 <= row["exposed"] <= 2*n and 0 <= row["kept"] <= 2*n, "Exposure or retention")
    require(0 <= 2*row["both"] <= row["clean_live"] <= min(row["kept"], 2*n - row["exposed"]),
            "Inconsistent mirrored score")
    require(row["clean_live"] <= n + row["both"], "Strict pass count")
    require(0 <= row["collateral"] <= 8*n and 0 <= row["words"] <= 2*n*5*96, "Budget count")
    require(all(0 <= row[key] <= 1 for key in ("macro", "macro_kept", "macro_exposed")), "Macro rate")


def verify_report(rep, stage, route, lock):
    require(rep["protocol"] == DESIGN["id"] and rep["stage"] == stage and rep["retrieval"] == route,
            "Wrong protocol")
    require(rep["code"] == code_hashes() and rep["statistics_sha"] == fingerprint(rep), "Code or result drift")
    require(rep["group"] == DESIGN["inner_digest"][stage] and 0 < rep["peak_bytes"] < 400_000_000, "Scope")
    require(rep["cache"] == (DESIGN["score_cache"] if route == "rrf" else None), "Cache")
    require(rep["frozen_sha"] == (pm.sha(compact(lock)) if stage == "recheck" else None), "Wrong lock")
    s = rep["statistics"]
    people, questions = (20, 545) if stage == "pilot" else (30, 701)
    cover = s["coverage"]
    n = cover["eligible"]
    require(n + cover.get("ineligible", 0) == questions and cover["adjacent"] + cover["separate"] == n,
            "Population counts")
    require(s["people"] == people and s["audit"]["rows"] == questions, "Sample size")
    expected = {"raw", "blanket"} | {m + "/" + k for m in DESIGN["methods"] for k in POLICIES}
    require(len(s["stress"]) == len(VARIANTS) * len(ACTIONS) * len(expected), "Number of methods")
    for variant in VARIANTS:
        for action in ACTIONS:
            prefix = variant + "/" + action + "/"
            for policy in expected:
                row = s["stress"][prefix + policy]
                check_row(row, n, cover)
                if variant == "ambiguous":
                    require(not row["both"] and row["exposed"] == row["kept"], "Leaked arm labels")
                if policy in ("raw", "blanket"):
                    value = 2*n if policy == "raw" else 0
                    require(row["both"] == 0 and row["kept"] == row["exposed"] == value, "Null control")
            for name in DESIGN["methods"]:
                joint = s["stress"][prefix + name + "/joint"]
                if not joint.get("greedy_difference"):
                    greedy = s["stress"][prefix + name + "/greedy"]
                    require(all(joint[key] == value for key, value in greedy.items()), "Equivalent methods")
    info = s["audit"]
    require(sum(info.get(k, 0) for k in ("withdraw", "positive", "other", "sensitive", "unresolved")) ==
            questions, "Label totals")
    for method in s["natural"].values():
        require(method["positive_last"] <= method["positive_any"] <= info["aligned_positive"], "Positive coverage")
        require(method["n4_capped"] <= method["n4_hit"] <= info["n4_present"] <= info["withdraw"],
                "Exposure counts")
        require(method["rotated_hit"] <= info["rotated_n"], "Rotated control")


def check_contrasts(summary, binder):
    rows = summary["contrasts"]
    require(len(rows) == len(DESIGN["contrasts"]), "Missing comparisons")
    rebuilt = []
    for record, (test, candidate, control) in zip(rows, DESIGN["contrasts"]):
        values = record["counts"]
        require(sum(f for _, _, f in values) == summary["people"], "Wrong resampling unit")
        require(sum(d * f for _, d, f in values) == summary["coverage"]["eligible"], "Unpaired source counts")
        require(all(d > 0 and f > 0 and abs(x) <= 2 * d for x, d, f in values), "Invalid histogram")
        restored = dict(test=test, candidate=candidate, control=control, **contrast(values))
        cases = [(test, 1)] if test != "noisy-minus-offpair" else [("noisy/correct", 1), ("offpair/correct", -1)]
        mean = 0
        total = 0
        for condition, sign in cases:
            a = summary["stress"][f"{condition}/{binder}/{candidate}"]
            b = summary["stress"][f"{condition}/{binder}/{control}"]
            mean += sign * (a["macro"] - b["macro"])
            total += sign * (a["both"] - b["both"])
        require(abs(mean - restored["delta"]) < 4e-9 and total == sum(x*f for x, _, f in values), "Contrast")
        rebuilt.append(restored)
    require(correct_holm(rebuilt) == rows, "Statistical results changed")


def verify(root=ROOT):
    lock = load(root / "freeze.json")
    pilot = load(root / "pilot.json")
    main = load(root / "recheck.json")
    sparse = load(root / "sparse.json")
    require({**freeze(root / "pilot.json"), "frozen_utc": lock["frozen_utc"]} == lock, "Pilot lock mismatch")
    require(choose(pilot["statistics"]) == lock["binder"], "Selection changed")
    require(pilot["produced_utc"] <= lock["frozen_utc"] <= main["start_utc"] <= sparse["start_utc"],
            "Incorrect run order")
    for report, stage, route in ((pilot, "pilot", "rrf"), (main, "recheck", "rrf"),
                                  (sparse, "recheck", "bm25")):
        verify_report(report, stage, route, lock)
    check_contrasts(main["statistics"], lock["binder"])
    require(sparse["statistics"]["audit"] == main["statistics"]["audit"], "Audit mismatch")
    require({k: v for k, v in main["statistics"]["natural"].items() if k.startswith("bm25/")} ==
            sparse["statistics"]["natural"], "Sparse rerun disagrees")
    return lock["binder"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    print("Verified dev-only R13-v1, 20 + 30 people, 545 + 701 questions, binder", verify(args.root))
