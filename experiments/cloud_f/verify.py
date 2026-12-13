"""Fast integrity and accounting checks. The full independent recount runs in replay.py."""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from integrity import CLOUD_CSV, RESULTS, SOURCE, provenance, require, verified
from recount import FIELDS, METHODS, SPLITS, check_seeds

LOCAL = {
    "cloud.json": "5a13a2e6281dc0bc56c62221f9aecbc93c605c5972c5e84ecc0d91c3e5724f75",
    "audit.json": "615ac54d2fad53b57b010dc40e657e5e3b8b1ece2b838b12ef44ac1d851d9f47",
    "graph.json": "ef42040ae28fa0a7441c80dfb97ab6aa3bac1398695de1ec8738bc3fa4bb3597",
}


def grouped(root):
    raw = verified(root / "summary.csv", CLOUD_CSV)
    require(len(raw) == 27658 and raw.count(b"\r\n") == 430, "Incorrect cloud CSV bytes")
    reader = csv.DictReader(io.StringIO(raw.decode("utf8"), newline=""))
    require(reader.fieldnames == FIELDS, "Wrong CSV schema")
    records = {}
    for line in reader:
        split, policy, group = (line[k] for k in FIELDS[:3])
        require(split in SPLITS and policy in METHODS, "Unexpected split or method")
        k = (split, policy, group)
        require(k not in records, "Repeated group")
        vals = {h: int(line[h]) for h in FIELDS[3:10] if h != "accuracy"}
        require(all(x >= 0 for x in vals.values()), "Negative count")
        require(vals["veto_violation"] == 0 and vals["correct"] / vals["n"] == float(line["accuracy"]),
                "Incorrect score or control")
        if group == "all":
            vals["ci"] = [float(line[h]) for h in FIELDS[10:]]
        else:
            require(all(line[h] == "" for h in FIELDS[10:]), "Unexpected secondary interval")
        records[k] = vals
    require(len(records) == 429, "Missing groups")
    return records


def verify(root=RESULTS, graph=None):
    provenance()
    for lock in ("PRE", "POLICY", "SECOND"):
        for line in (SOURCE / (lock + ".lock")).read_text(encoding="utf8").splitlines():
            digest, path = line.split()
            verified(SOURCE / Path(path).name, digest)
    rows = grouped(root)
    cloud = json.loads(verified(root / "cloud.json", LOCAL["cloud.json"]))
    audit = json.loads(verified(root / "audit.json", LOCAL["audit.json"]))
    require(check_seeds() == audit["disjoint_seeds"] and audit["unique_cf01_trajectories"] == 464,
            "Unexpected sample")
    for split, (_, people) in SPLITS.items():
        part = audit["primary"][split]
        require(part["actors"] == people, "Wrong actor count")
        expected = rows[split, "exact", "all"]
        for policy in METHODS:
            item = rows[split, policy, "all"]
            closed = rows[split, policy, "closed"]
            require(item["n"] == people*60 == item["good_act"] + item["wrong_act"] + item["ask"]
                    + closed["n"] and closed["n"] == closed["correct"], "Action accounting")
            for parts in (("closed", "open"), ("menu2", "menu3"), ("idle", "compare", "private", "life")):
                for key in ("n", "correct", "ask", "good_act", "wrong_act"):
                    require(sum(rows[split, policy, label][key] for label in parts) == item[key], "Subgroups")
            avg, low, high = item["ci"]
            require(low <= avg <= high and math.isclose(avg, (item["correct"] - expected["correct"]) / item["n"],
                                                       abs_tol=1e-10), "Inconsistent interval")
        for subset in ("all", "free"):
            for policy in ("F1", "near", "last", "exact"):
                for name, value in part["strata"][subset][policy].items():
                    require(value == rows[split, policy, subset][name], "Independent recount")
        ds = part["deletion_sensitivity"]
        n = rows[split, "F1", "erase"]["n"]
        require(sum(v for k, v in ds.items() if k.startswith("erased_")) == n, "Deletion categories")
        require(ds["changed_F1"] <= ds["read_if_retained_F1"] <= n - ds["erased_private"]
                - ds["erased_risk_expired"], "Inconsistent deletion effect")
        if split != "dev":
            diag = cloud["disagreement"][split]
            for prefix, policy in (("scope", "exact"), ("window", "F0"), ("risk", "F1noRisk"),
                                   ("vs_pool", "pool"), ("vs_near", "near")):
                require(diag[prefix + "_fix"] - diag[prefix + "_harm"] ==
                        rows[split, "F1", "all"]["correct"] - rows[split, policy, "all"]["correct"],
                        "Inconsistent repairs and harms")
    for key, extra in audit["exact_ask_budget"].items():
        official = cloud["cf02"][key]
        details = extra["rows"]
        require(details["matched"]["ask"] == details["F"]["ask"] ==
                extra["added_asks"] + details["near"]["ask"], "Unmatched post-hoc budget")
        for policy in ("exact", "near", "select", "F"):
            v = details[policy]
            require(v["n"] == 12000 and v["wrong_act"] == official[policy + "_wrong"] and
                    v["correct"] == official[policy + "_correct"] and v["ask"] == official[policy + "_ask"],
                    "CF-02 count")
            cost = v["wrong_act"] + .25 * (v["n"] - v["correct"] - v["wrong_act"])
            require(cost == official[policy + "_cost"], "CF-02 cost")
    if graph is not None:
        graph_data = json.loads(verified(graph, LOCAL["graph.json"]))
        require(graph_data["smoke_passed"] and graph_data["stop"]["strategies"] == ["ask"]
                and graph_data["action_invented_affect"]["first_approved"]
                and not graph_data["baseline_invented_affect"]["first_approved"], "Graph regression evidence")
    print("Source, cloud summary, 429 groups and local diagnostics verified.",
          "Scripted graph evidence checked." if graph is not None else "Graph evidence not supplied.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--graph", type=Path, help="Optional independent graph probe output")
    args = parser.parse_args()
    graph = args.graph or (RESULTS / "graph.json" if args.results == RESULTS else None)
    verify(args.results, graph)
