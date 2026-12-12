"""Verify raw evidence against the frozen split and print paired differences."""
import argparse
from collections import Counter
import json
from pathlib import Path

from replay import HERE, CATEGORIES, content_hash, dataset


DIGEST = {
    "stress": "b9c8ab685d74bbb817b742ea5480a08cc416ca821762bb50b8194d47e3adfed7",
    "dev": "3099a35883f58d2308571307feb03a0454c6d6565ce1f6b1c676a3fd52af023a",
    "holdout": "c8c9ef753a794abac58dc13d1ff962d3c3c322858923bc85a6f7421576cefbd5",
}


def require(test, msg):
    if not test:
        raise ValueError(msg)


def audit_data():
    previous = set()
    for split, digest in DIGEST.items():
        require(content_hash(HERE / f"{split}.psv") == digest, f"{split} data changed")
        rows = dataset(split)
        seen = set()
        for row in rows:
            seen.update({row["actor"], row["tid"], row["text"]})
            seen.update(item["key"] for item in row["facts"])
        require(not previous.intersection(seen), "Shared actor, turn, query or key across splits")
        previous.update(seen)


def audit_run(path):
    run = json.loads(path.read_text(encoding="utf-8"))
    split = run["split"]
    require(run["data_sha256"] == DIGEST[split], f"{path} split digest mismatch")
    rows = dataset(split)
    queries = [row for row in rows if row["kind"]]
    turns = {row["tid"]: row for row in rows if not row["kind"]}
    require(run["turns"] == len(rows), "Wrong number of turns")
    require(len(run["predictions"]) == len(queries), "Missing/extra prediction")
    counts = Counter()
    by_kind = Counter()
    totals = Counter()
    correct = {}
    for query, pred in zip(queries, run["predictions"]):
        actor, day, kind = query["actor"], query["day"], query["kind"]
        key = (actor, day, kind)
        require(key == (pred["actor"], pred["day"], pred["kind"])
                and query["text"] == pred["question"], "Wrong question")
        require(query["gold"] == list(map(tuple, pred["gold"]))
                and query["banned"] == list(map(tuple, pred["banned"])), "Wrong labels")
        gold, chosen = query["gold"], list(map(tuple, pred["retrieved"]))
        banned = {item[0] for item in query["banned"]}
        # Match as multisets, independently of the original exact-set calculation.
        hit = Counter(chosen) == Counter(gold)
        correct[key] = hit
        by_kind[kind] += hit
        totals[kind] += 1
        counts["exact"] += hit
        counts["invalid"] += any(tid not in turns or turns[tid]["actor"] != actor
                                 or turns[tid]["day"] >= day for tid, _ in chosen)
        if gold:
            counts["answerable"] += 1
            counts["top5"] += all(item in chosen[:5] for item in gold)
            if len(gold) == 1:
                counts["single"] += 1
                counts["first"] += gold == chosen[:1]
            if banned:
                counts["ban"] += 1
                counts["forbidden"] += any(item[0] in banned for item in chosen)
        else:
            counts["unknown_nonempty"] += bool(chosen)
        require(hit == pred["exact"], f"{key} exactness label was changed")
    metrics = {
        "exact_by_kind": {k: [by_kind[k], totals[k]] for k in CATEGORIES},
        "exact_all": [counts["exact"], len(queries)],
        "all_required_at_5": [counts["top5"], counts["answerable"]],
        "first_correct": [counts["first"], counts["single"]],
        "unknown_nonempty": [counts["unknown_nonempty"], totals["unknown"]],
        "forbidden_on_answerable": [counts["forbidden"], counts["ban"]],
        "cross_user_or_bad_source": [counts["invalid"], len(queries)],
    }
    require(metrics == run["metrics"], f"{path} metrics disagree with raw evidence")
    return split, correct, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="*")
    args = parser.parse_args()
    audit_data()
    print("Split digests and disjoint actor, input, key and turn sets verified.")
    baseline, split = None, None
    for path in args.runs:
        current, outcomes, metrics = audit_run(path)
        if baseline is None:
            baseline, split = outcomes, current
        require(split == current, "Only pair runs on the same split")
        gained = [key for key in outcomes if outcomes[key] and not baseline[key]]
        lost = [key for key in outcomes if baseline[key] and not outcomes[key]]
        delta = Counter(key[0] for key in gained)
        delta.subtract(key[0] for key in lost)
        report = dict(run=path.name, split=split, metrics=metrics,
                      gained=gained, lost=lost, delta_by_actor={
                          actor: delta[actor] for actor in sorted({k[0] for k in outcomes})
                      })
        print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
