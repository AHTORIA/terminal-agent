"""Independent checks using only public evidence IDs and the released numeric trace."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics


def check(ok, what):
    if not ok:
        raise ValueError(what)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def budget_check(run, config, receipt):
    rows = read(run / "meter.json")
    measures = read(run / "measurements.json")
    expected = []
    for block in config["dataset"]["blocks"]:
        for j in range(block["turns"]):
            for kind in ("analyze", "evolve"):
                expected.append((block["n"], j, kind))
        expected.extend((block["n"], j, "keywords") for j in range(block["questions"]))
    check(len(rows) == len(expected) == 1880, "Wrong budget")
    stops = set()
    for i, (actual, item) in enumerate(zip(rows, expected, strict=True)):
        check((actual["block"], actual["step"], actual["kind"]) == item and actual["seq"] == i,
              "Missing or misaligned request")
        check(actual["http"] == 200 and actual["signature"] == receipt["signature"], "Bad request")
        if actual["stop"] == "length" and actual["kind"] == "keywords":
            stops.add(item[:2])
    for kind, aggregate in measures["costs"].items():
        part = [r for r in rows if r["kind"] == kind]
        check(aggregate["n"] == len(part) and
              aggregate["length_stops"] == sum(r["stop"] == "length" for r in part) and
              aggregate["input_tokens"] == sum(r["input"] for r in part) and
              aggregate["output_tokens"] == sum(r["output"] for r in part) and
              aggregate["request_seconds"] == round(sum(r["ms"] for r in part) / 1000, 3),
              "Token or runtime accounting mismatch")
    return stops


def verify(data_path, run):
    contract = Path(__file__).resolve().parents[1] / "contract.json"
    config = read(contract)
    check(sha(data_path) == config["dataset"]["sha256"], "Data edition mismatch")
    receipt = read(run / "complete.json")
    replay = read(run / "replay_verified.json")
    check(sha(contract) == receipt["contract"] == replay["contract"], "Contract mismatch")
    check(receipt["status"] == "completed" and replay["status"] == "replayed", "Incomplete")
    check(receipt["sha256"] == replay["sha256"], "Replay mismatch")
    for name, digest in receipt["sha256"].items():
        check(sha(run / name) == digest, "Wrong release artifact")
    for mode in ("live", "replay"):
        attempt = read(run / f"attempt_{mode}.json")
        accounting = attempt["accounting"]
        check(attempt["exit_status"] == 0 and not accounting["errors"] and
              accounting["cached"] == (1880 if mode == "replay" else 0) and
              attempt["signature"] == receipt["signature"], "Incomplete attempt")
    stops = budget_check(run, config, receipt)
    public = read(data_path)
    predictions = read(run / "predictions.json")
    outcomes = read(run / "outcomes.json")
    scores = read(run / "scores.json")
    n = 0
    values = Counter()
    by_group = {b["id"]: Counter() for b in config["dataset"]["blocks"]}
    retained = {"raw": [], "keywords": []}
    contexts = Counter()
    eligible_stops = Counter()
    for b, (block, batch) in enumerate(zip(config["dataset"]["blocks"], predictions, strict=True)):
        sample = public[b]
        check(sample["sample_id"] == block["id"], "Dialogue order")
        ids = [turn["dia_id"] for i in range(1, block["sessions"] + 1)
               for turn in sample["conversation"][f"session_{i}"]]
        check(len(ids) == len(set(ids)) == block["turns"], "Duplicate or missing turn")
        for j, (probe, row) in enumerate(zip(sample["qa"], batch, strict=True)):
            trace = outcomes[n]
            n += 1
            reference = set(probe["evidence"])
            active = probe["category"] in (1, 2, 3, 4) and bool(reference)
            check(trace["key"] == f"{block['id']}.{j}" and trace["included"] == active,
                  "Incorrect question alignment")
            if not active:
                check(not any(x is not None for x in trace["all10"].values()), "Leak into scored set")
                continue
            values["n"] += 1
            local = by_group[block["id"]]
            local["n"] += 1
            if (b, j) in stops:
                eligible_stops["n"] += 1
            for query in ("raw", "keywords"):
                record = row[query]
                ranks = record["ranked"]
                linked = list(dict.fromkeys(record["trace"]))
                matched = record["dense_matched"]
                check(len(matched) == len(linked) and linked[:10] == ranks["amem"] and
                      matched[:10] == ranks["dense"], "Variable source budget mismatch")
                for name, order in (("linked", linked), ("dense", matched)):
                    contexts[f"{name}.{query}"] += reference <= {ids[p] for p in order}
                retained[query].append(len(set(ranks["amem"]) & set(ranks["anchors"])))
                for method in config["evaluation"]["methods"]:
                    order = ranks[method]
                    check(len(order) == len(set(order)) == 10 and
                          all(type(p) is int and 0 <= p < len(ids) for p in order), "Invalid offset")
                    key = method + "." + query
                    ok = reference <= {ids[p] for p in order}
                    check(int(ok) == trace["all10"][key], "Per-question coverage mismatch")
                    values[key] += ok
                    local[key] += ok
                    if (b, j) in stops:
                        eligible_stops[key] += ok
            left = trace["all10"]["amem.keywords"]
            right = trace["all10"]["dense.keywords"]
            values["wins" if left > right else "losses" if left < right else "ties"] += 1
    check(n == len(outcomes) == 304 and values["n"] == 231, "Coverage count")
    for label, counts in [("overall", values)] + list(by_group.items()):
        section = scores["overall"] if label == "overall" else scores["by_block"][label]
        for method, report in section["methods"].items():
            check(report["all10_count"] == counts[method] and math.isclose(
                report["all10"], counts[method] / counts["n"]), "Aggregate coverage mismatch")
    for query, records in scores["variable_budget"].items():
        for field, key in (("amem", "linked."), ("dense", "dense.")):
            check(math.isclose(contexts[key + query] / values["n"], records[field]),
                  "Variable budget coverage mismatch")
    for field in ("n", "wins", "losses", "ties"):
        check(values[field] == receipt["primary"][field], "Primary contrast mismatch")
    return {
        "verified": True, "questions": n, "included": values["n"],
        "all10": dict(values), "variable_budget_hits": dict(contexts),
        "exploratory": {
            "anchor_sources_kept_in_top10": {
                q: dict(mean=statistics.mean(xs), median=statistics.median(xs),
                        histogram=dict(Counter(xs))) for q, xs in retained.items()},
            "eligible_queries_with_keyword_length_stop": dict(eligible_stops),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.data, args.run), ensure_ascii=True))


if __name__ == "__main__":
    main()
