"""R02C. Can the panel identify revision topology? Exploratory, new public perturbation."""
from __future__ import annotations

import argparse
from collections import defaultdict, Counter
import hashlib
import json
from pathlib import Path
import random
import re
import statistics

from validmem import corpus, end_day, pair_scores, file_sha, MODULE, decide
from core.admission import components
from validmem_score import describe
from paired import paired


def lang(text):
    return bool(re.search(r"[\u3400-\u9fff]", text))


def competition(records, cases, seed):
    names = list(records)
    index = {name: i for i, name in enumerate(names)}
    edges = set()
    for name, row in records.items():
        if row.get("supersedes") in index:
            edges.add((index[row["supersedes"]], index[name]))
        if row.get("superseded_by") in index:
            edges.add((index[name], index[row["superseded_by"]]))
    group_of, replaced = components(len(records), sorted(edges))
    groups = defaultdict(list)
    for i, name in enumerate(names):
        groups[group_of[i]].append(name)
    rng = random.Random(seed)
    for c in cases:
        original = set().union(c["ground_truth"], c["superseded_decoys"], c["expired_decoys"],
                               c["irrelevant_decoys"])
        today = c["current_day"]
        selected = {m for m in original if records[m]["created_day"] <= today}
        if not set(c["ground_truth"]).issubset(selected):
            raise ValueError("Unseen label")
        blocked = {group_of[index[m]] for m in original}
        same_language = lang(c["query"])
        remaining = 15
        choices = []
        for k, ids in groups.items():
            if k in blocked or any(records[m]["created_day"] > today for m in ids):
                continue
            if len(ids) > 1 and not any(index[m] not in replaced and
                    (end_day(records[m]) is None or end_day(records[m]) >= today) for m in ids):
                continue
            choices.append((len(ids) < 2, lang(records[ids[0]]["description"]) != same_language,
                            records[ids[0]]["domain"] != c["domain"], rng.random(), ids))
        for *_, chain in sorted(choices):
            if len(chain) <= remaining:
                selected.update(chain)
                remaining -= len(chain)
            if remaining == 0:
                break
        yield sorted(selected, key=lambda i: hashlib.sha256(f"{seed}/{i}".encode()).digest())


def eligibility(p):
    groups, removed = components(len(p["ids"]), p["links"])
    possible = {i for i, last in enumerate(p["last"])
                if i not in removed and (last is None or last >= p["today"])}
    if p["past"]:
        past_groups = {groups[i] for i in removed}
        possible = removed | {i for i in possible if groups[i] not in past_groups}
    return groups, possible, {idx for edge in p["links"] for idx in edge}


def policies(p, key):
    groups, okay, linked = eligibility(p)
    scores = p["scores"][key]
    best = lambda pool: max(pool, key=lambda j: (scores[j], -j), default=None)
    top = best(range(len(scores)))
    if top is None:
        raise ValueError("No candidates")
    neighbors = {i for edge in p["links"] if top in edge for i in edge}
    component = {i for i, g in enumerate(groups) if g == groups[top]}
    result = dict(
        raw=top,
        filter=best(okay),
        stop=best({top} & okay),
        family=best(component & okay),
        bucket=best((linked if top in linked else {top}) & okay),
        one_hop=best(({top} | neighbors) & okay),
        backfill_linked=best(okay) if top in linked else best({top} & okay),
        prefer_linked=best(okay & linked) if okay & linked else best({top} & okay),
    )
    predictions = {m: p["ids"][i] if i is not None else None for m, i in result.items()}
    # Sanity check against runtime policy, independent of the evaluation labels.
    for name in ("family", "filter", "stop", "raw"):
        if decide(p, key, name)[0] != predictions[name]:
            raise ValueError("Control mismatch")
    return predictions


def assess(panels, cases):
    counts = []
    for p in panels:
        g, allowed, linked = eligibility(p)
        counts.append(len({g[i] for i in allowed & linked}))
    report = dict(n=len(counts), number_competing=sum(c >= 2 for c in counts), histogram=dict(Counter(counts)),
                  mean_pool=statistics.mean(len(p["ids"]) for p in panels), methods={}, contrasts={})
    gold = [next(iter(c["ground_truth"]), None) for c in cases]
    blocks = [c["subcategory"] for c in cases]
    details = [dict(i=i) for i in range(len(cases))]
    for key in ("ce", "bge", "e5", "bm25", "rrf"):
        matrix = [policies(p, key) for p in panels]
        for i, predictions in enumerate(matrix):
            details[i][key] = predictions
        for method in matrix[0]:
            name = key + "/" + method
            outputs = [row[method] for row in matrix]
            report["methods"][name] = describe(gold, outputs, cases, range(len(cases)))
            if method != "family":
                report["contrasts"][name] = paired(
                    [int(y == row["family"]) for y, row in zip(gold, matrix, strict=True)],
                    [int(y == row[method]) for y, row in zip(gold, matrix, strict=True)], blocks)
                report["contrasts"][name]["different"] = sum(row[method] != row["family"] for row in matrix)
    return report, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--encoders", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    seeds = [42, 17, 701]
    records, cases = corpus(args.data)
    config = dict(data=file_sha(args.data), seeds=seeds, program=file_sha(__file__),
                  policy=file_sha(MODULE / "core" / "admission.py"), threads=args.threads,
                  dependencies={file:file_sha(Path(__file__).with_name(file)) for file in (
                      "validmem.py", "validmem_score.py", "encoders.py", "encoders.json", "ranking.py", "paired.py")})
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = args.out / "config.json"
    if args.resume:
        if json.loads(cfg.read_text()) != config:
            raise ValueError("Incompatible resume")
    elif any(args.out.iterdir()):
        raise ValueError("Choose a new destination")
    else:
        cfg.write_text(json.dumps(config), encoding="utf8")
    results = {"config": config, "by_seed": {}}
    outputs = pair_scores(args.out, args.data, seeds, args.encoders, args.threads, pool_function=competition)
    with (args.out / "panels.jsonl").open("w", encoding="utf8", newline="\n") as f:
        for p in outputs:
            f.write(json.dumps(p, separators=(",", ":")) + "\n")
    with (args.out / "predictions.jsonl").open("w", encoding="utf8", newline="\n") as f:
        for seed in seeds:
            panel = [p for p in outputs if p["seed"] == seed]
            for i, (p, ids) in enumerate(zip(panel, competition(records, cases, seed), strict=True)):
                if p["ids"] != ids or i != p["i"]:
                    raise ValueError("Candidate set mismatch")
            report, details = assess(panel, cases)
            results["by_seed"][str(seed)] = report
            for d in details:
                f.write(json.dumps(dict(seed=seed, **d), separators=(",", ":")) + "\n")
            print(seed, report["number_competing"], {k: m["correct"] for k, m in report["methods"].items()
                                                    if k.startswith("ce/")}, flush=True)
    (args.out / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
