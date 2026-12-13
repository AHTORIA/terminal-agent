"""Paired block sensitivity analysis for the secondary R07 in-process adapter control."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from statistics import fmean, median

from report import FILES, HERE, check, digest, load, stats
from workload import POSTS, PROTOCOL, QUERIES, sample

DESIGN = load(HERE / "crossover.json")
TABLES = {"memory_facts", "memory_title_facts", "memory_turns", "memory_events", "memory_topics",
          "companion_controls", "companion_tasks", "companion_tools", "companion_care_days", "retired_turns"}


def contrast(blocks, kinds, position):
    paired = [[row for row in block if row[1] in kinds] for block in blocks]
    check(len({len(b) for b in paired}) == 1 and all(b for b in paired), "unbalanced block")
    path = [r[position] for b in paired for r in b]
    vault = [r[position + 1] for b in paired for r in b]
    differences = [v - p for v, p in zip(vault, path)]
    means = [fmean(r[position + 1] - r[position] for r in b) for b in paired]
    rng = random.Random(DESIGN["seed"])
    intervals = sorted(fmean(rng.choices(means, k=len(means))) for _ in range(DESIGN["bootstrap_reps"]))
    lo, hi = int(.025 * len(intervals)), int(.975 * len(intervals))
    order = {arm: round(fmean(r[position + 1] - r[position] for b in paired for r in b if r[2] == arm), 2)
             for arm in ("path", "vault")}
    return dict(blocks=len(means), observations=len(differences), path_us=stats(path), vault_us=stats(vault),
                mean_delta_us=round(fmean(means), 2), median_pair_delta_us=round(median(differences), 2),
                positive_blocks=sum(x > 0 for x in means), median_block_delta_us=round(median(means), 2),
                mean_delta_by_first_us=order,
                bootstrap_95_mean_delta_us=[round(intervals[lo - 1], 2), round(intervals[hi - 1], 2)])


def summarize(file):
    r = load(file)
    check(r["id"] == DESIGN["id"] and r["source"] == PROTOCOL["sources"]["vault"], "wrong experiment")
    check(PROTOCOL["sources"]["path"] == r["source"], "different revision")
    check(r["scripts"] == {k: digest(HERE / k) for k in FILES | {"crossover.json", "crossover.py"}},
          "producer hash")
    check(set(r["matched_tables"]) == TABLES, "missing logical comparison")
    check(r["footprint"]["path"]["rows"] == r["footprint"]["vault"]["rows"], "unequal counts")
    check(r["footprint"]["path"]["rows"]["memory_turns"] == DESIGN["turns"], "incomplete run")
    check(0 < r["peak_rss"] < PROTOCOL["peak_rss_bytes_limit"], "RSS budget")
    rows = r["rows"]
    check(len(rows) == DESIGN["turns"], "row count")
    width = DESIGN["block"]
    for ix, (i, kind, first, p, v, pg, vg) in enumerate(rows):
        check(i == ix + 1 and kind == sample(DESIGN["profile"], i).kind, "turn order")
        check(first == ("path" if ix % width < width // 2 else "vault"), "arm order")
        check(0 < p <= pg and 0 < v <= vg, "invalid clock")
    kept = rows[DESIGN["warmup"]:]
    blocks = [kept[i:i + width] for i in range(0, len(kept), width)]
    check(len(blocks) == 45 and all(len(b) == width for b in blocks), "block count")
    out = {}
    for label, kinds in (("all", set(PROTOCOL["cycle"])), ("write", POSTS),
                         ("query", QUERIES), ("chat", ("chat",))):
        out[label] = dict(node=contrast(blocks, kinds, 3), guarded=contrast(blocks, kinds, 5))
    return dict(raw_sha256=digest(file), wall_us=r["wall_us"], peak_rss=r["peak_rss"],
                warmup=DESIGN["warmup"], analyzed=len(kept), estimates=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--save", type=Path)
    group.add_argument("--verify", type=Path)
    args = parser.parse_args()
    summary = summarize(args.run)
    if args.save:
        with args.save.open("xb") as f:
            f.write((json.dumps(summary, indent=1, sort_keys=True) + "\n").encode())
    if args.verify:
        check(load(args.verify) == summary, "paired summary mismatch")
    print(json.dumps(summary["estimates"]["all"], indent=1))


if __name__ == "__main__":
    main()
