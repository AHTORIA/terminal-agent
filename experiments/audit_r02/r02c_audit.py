"""R02C pre-specified stress check of the post-hoc R02 prefer_top3 rule.

Only reads final public panels and aggregate checks. No encoder or generation.
"""

from collections import Counter
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from audit import summarize
from checks import digest, historical, last_date, pair_edges, read
from rules import Inputs, controls, decide, graph, validate

PLAN_SHA = "029763b9703d0daa98ea0d7620cc7970ce3b4be3bf4491637da603f3df20a8e0"
MATCH = {"raw": "raw", "filter": "filter", "stop": "stop", "family": "family",
         "linked_bucket": "bucket", "one_hop": "one_hop", "prefer_link": "prefer_linked"}


def verify_plan(path):
    plan_file = HERE / "r02c_plan.json"
    validate(digest(plan_file) == PLAN_SHA, "Supplemental plan drift")
    plan = read(plan_file)
    validate(digest(HERE / "rules.py") == plan["rules_sha256"], "Counterexample has changed")
    validate(digest(HERE / "audit.json") == plan["r02_audit_sha256"], "R02 record has changed")
    validate(digest(path) == plan["validmem_sha256"], "Wrong public dataset")
    return plan


def independent_pools(records, cases, edges, seed):
    """Use component membership, without importing the R02C generator."""
    rng = random.Random(seed)
    keys = list(records)
    lookup = {mid: i for i, mid in enumerate(keys)}
    local_edges = [(lookup[a], lookup[b]) for a, b in edges]
    _, out, parts = graph(len(keys), local_edges)
    # Generator enumerates components by the first record encountered, not by set order.
    ordered = [[keys[i] for i in sorted(part)] for part in sorted(parts, key=min)]
    lang = lambda s: bool(re.search(r"[\u3400-\u9fff]", s))
    for case in cases:
        day = case["current_day"]
        base = {mid for key in ("ground_truth", "expired_decoys", "superseded_decoys",
                                "irrelevant_decoys") for mid in case[key]}
        selected = {mid for mid in base if records[mid]["created_day"] <= day}
        options = []
        for part in ordered:
            if not base.isdisjoint(part) or any(records[i]["created_day"] > day for i in part):
                continue
            if len(part) > 1 and not any(
                not out[lookup[mid]] and (last_date(records[mid]) is None or last_date(records[mid]) >= day)
                for mid in part
            ):
                continue
            lead = records[part[0]]
            options.append((len(part) == 1, lang(lead["description"]) != lang(case["query"]),
                            lead["domain"] != case["domain"], rng.random(), part))
        left = 15
        for _, _, _, _, part in sorted(options):
            if len(part) <= left:
                selected.update(part)
                left -= len(part)
            if not left:
                break
        yield sorted(selected, key=lambda mid: hashlib.sha256(f"{seed}/{mid}".encode()).digest())


def verify_row(p, index, seed, case, expected, records, edges):
    validate(p["i"] == index and p["seed"] == seed and p["ids"] == expected,
             "R02C panel order or composition mismatch")
    validate(len(case["ground_truth"]) <= 1 and set(case["ground_truth"]) <= set(expected), "Gold drift")
    positions = {mid: i for i, mid in enumerate(expected)}
    observed = tuple(sorted((positions[a], positions[b]) for a, b in edges if a in positions and b in positions))
    validate(observed == tuple(map(tuple, p["links"])), "Edge mismatch")
    validate([last_date(records[mid]) for mid in expected] == p["last"] and
             [int(records[mid]["created_day"]) for mid in expected] == p["born"] and
             p["today"] == case["current_day"], "Timestamp mismatch")
    validate(historical(case["query"]) == p["past"], "Historical classifier drift")
    x = Inputs(tuple(p["scores"]["ce"]), tuple(p["born"]), tuple(p["last"]), p["today"],
               observed, p["past"])
    choices, diag = decide(x)
    parts = graph(len(expected), observed)[-1]
    count = sum(bool(d & diag["linked"]) for d in parts)
    return choices, diag, count


def cluster(deltas, groups):
    """Pairwise ratio of sums, matching the original subcategory order and random stream."""
    keys = list(dict.fromkeys(groups))
    validate(len(keys) == 15, "Unexpected subcategory count")
    counts = np.array([groups.count(g) for g in keys])
    gain = np.array([sum(x for x, k in zip(deltas, groups, strict=True) if k == g) for g in keys])
    rng = np.random.default_rng(20261213)
    idx = rng.integers(0, len(keys), size=(10_000, len(keys)))
    estimates = gain[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return dict(delta=sum(deltas) / len(deltas),
                block_bootstrap95=np.quantile(estimates, (0.025, 0.975)).tolist(),
                draws=10_000, seed=20261213,
                by_subcategory={g: dict(n=int(n), delta_hits=int(v))
                                for g, n, v in zip(keys, counts, gain, strict=True)})


def evaluate(records, cases, edges, seed, rows, official):
    items = []
    for i, (case, p, expected) in enumerate(zip(
        cases, rows, independent_pools(records, cases, edges, seed), strict=True
    )):
        items.append(verify_row(p, i, seed, case, expected, records, edges))
    choices, details, components = zip(*items, strict=True)
    hist = {str(k): n for k, n in Counter(components).items()}
    competing = sum(n >= 2 for n in components)
    validate(hist == official["histogram"] and competing == official["number_competing"],
             "Competition histogram mismatch")
    gold = [r["ids"].index(c["ground_truth"][0]) if c["ground_truth"] else None
            for r, c in zip(rows, cases, strict=True)]
    family = [v["family"] for v in choices]
    for local, original in MATCH.items():
        model = official["methods"]["ce/" + original]
        recovered = summarize([v[local] for v in choices], family, gold, details, cases, rows)
        for key, value in recovered.items():
            if key not in {"ineligible_predictions", "versus_family"}:
                validate(model[key] == value, "Frozen CE method mismatch")
    groups = [c["subcategory"] for c in cases]
    # Independently recover the reported primary contrast of the main stress experiment.
    check = cluster([int(v["family"] == g) - int(v["linked_bucket"] == g)
                     for v, g in zip(choices, gold, strict=True)], groups)
    validate(check["block_bootstrap95"] == official["contrasts"]["ce/bucket"]["ci95"],
             "Cluster interval implementation drift")
    rival = [v["prefer_top3"] for v in choices]
    comparison = summarize(rival, family, gold, details, cases, rows)
    deltas = [int(p == g) - int(f == g) for p, f, g in zip(rival, family, gold, strict=True)]
    return dict(n=len(rows), competing=competing, sufficient_competition=competing * 2 >= len(rows),
                eligible_components=hist, checked_ce_panels=len(MATCH), checked_bucket_interval=True,
                family=official["methods"]["ce/family"], prefer_top3=comparison,
                prefer_top3_minus_family=cluster(deltas, groups))


def measure(data_path, run):
    plan = verify_plan(data_path)
    primary = read(run / "summary.json")
    validate(primary["config"]["data"] == plan["validmem_sha256"] and
             primary["config"]["program"] == plan["r02c_generator_sha256"] and
             primary["config"]["seeds"] == plan["seeds"], "R02C run config mismatch")
    data = read(data_path)
    cases, records = data["cases"], {r["mem_id"]: r for r in data["memories"]}
    edges = pair_edges(records)[0]
    panels = run / "panels.jsonl"
    raw = list(map(json.loads, panels.read_bytes().splitlines()))
    validate(len(cases) == plan["n_questions"] and len(raw) == len(cases) * len(plan["seeds"]),
             "Incomplete panel")
    return dict(plan=PLAN_SHA, generator=primary["config"]["program"], panel_sha256=digest(panels),
                primary_sha256=digest(run / "summary.json"), numpy=np.__version__,
                files={f: digest(HERE / f) for f in ("r02c_audit.py", "checks.py", "rules.py", "audit.py")},
                synthetic=controls(), diagnostic_only=True, by_seed={
                    str(seed): evaluate(records, cases, edges, seed, [r for r in raw if r["seed"] == seed],
                                        primary["by_seed"][str(seed)])
                    for seed in plan["seeds"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--emit", action="store_true")
    args = parser.parse_args()
    result = measure(args.data, args.run)
    output = HERE / "r02c_audit.json"
    if args.emit:
        with output.open("x", encoding="utf8", newline="\n") as fh:
            json.dump(result, fh, sort_keys=True, allow_nan=False, indent=2)
            fh.write("\n")
    validate(result == read(output), "Archived R02C diagnostic diverged")
    for seed, run in result["by_seed"].items():
        print(seed, run["competing"], run["family"]["correct"], run["prefer_top3"]["correct"],
              run["prefer_top3_minus_family"]["block_bootstrap95"])


if __name__ == "__main__":
    main()
