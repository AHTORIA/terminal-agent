"""Rebuild candidate inputs independently of the project policy and scorer."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re

from rules import Inputs, validate


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def last_date(row):
    value = row["expires_at"]
    match = re.fullmatch(r"(?:day_?)?(\d+)", str(value))
    if match:
        return int(match.group(1))
    validate(value in (None, "null"), "Unknown expiry encoding")
    return int(row["created_day"]) + 14 if row["type"] == "project-status" else None


def historical(question):
    english = ("originally", "original", "previously", "previous", "formerly", "old", "initially",
               "initial", "prior", "before", "used to", "in the past", "earlier", "back then",
               "at first", "history of", "first time")
    chinese = ("原先", "原来", "起初", "最初", "一开始", "曾经", "以往", "之前", "以前",
               "原本", "旧的", "过去", "当时", "最早")
    return any(t in question for t in chinese) or any(
        re.search(r"\b" + re.escape(t) + r"\b", question, re.I) for t in english)


def pair_edges(records):
    older = {(r.get("supersedes"), m) for m, r in records.items() if r.get("supersedes")}
    newer = {(m, r.get("superseded_by")) for m, r in records.items() if r.get("superseded_by")}
    validate(all(x in records and y in records for x, y in older | newer), "Unknown endpoint")
    return older | newer, dict(edges=len(older | newer), single_direction=len(older ^ newer),
                               equal_birth=sum(records[x]["created_day"] == records[y]["created_day"]
                                               for x, y in older | newer),
                               reversed_birth=sum(records[x]["created_day"] > records[y]["created_day"]
                                                  for x, y in older | newer))


def overlap(cases):
    by_query, by_gold = defaultdict(set), defaultdict(set)
    for case in cases:
        by_query[case["query"]].add(case["subcategory"])
        for gold in case["ground_truth"]:
            by_gold[gold].add(case["subcategory"])
    return dict(n=len(cases), positives=sum(bool(c["ground_truth"]) for c in cases),
                unique_gold=len(by_gold), unique_queries=len(by_query),
                gold_in_multiple_subcategories=sum(len(groups) > 1 for groups in by_gold.values()),
                query_in_multiple_subcategories=sum(len(groups) > 1 for groups in by_query.values()),
                subcategories=len({c["subcategory"] for c in cases}))


def checked_seed(records, cases, edges, panels, seed):
    rng = random.Random(seed)
    converted, missing = [], Counter()
    for idx, (case, p) in enumerate(zip(cases, panels, strict=True)):
        validate(p["i"] == idx and p["seed"] == seed, "Panel order differs")
        validate(len(case["ground_truth"]) <= 1, "This audit assumes zero or one target")
        listed = {mid for source in ("ground_truth", "superseded_decoys", "expired_decoys",
                                     "irrelevant_decoys") for mid in case[source]}
        noise = [mid for mid in records if mid not in listed]
        rng.shuffle(noise)
        day = case["current_day"]
        candidates = [mid for mid in listed.union(noise[:15]) if records[mid]["created_day"] <= day]
        candidates.sort(key=lambda mid: hashlib.sha256(f"{seed}/{mid}".encode()).digest())
        validate(candidates == p["ids"] and set(case["ground_truth"]).issubset(candidates),
                 "Candidate pool mismatch")
        local = {mid: i for i, mid in enumerate(candidates)}
        present = [(local[x], local[y]) for x, y in edges if x in local and y in local]
        validate(sorted(present) == list(map(tuple, p["links"])), "Revision edges differ")
        external = [(x, y) for x, y in edges if x in local and y not in local
                    and records[y]["created_day"] <= day]
        missing["queries_with_external_successor"] += bool(external)
        missing["available_external_successor_links"] += len(external)
        missing["candidate_gold_with_external_successor"] += any(
            x in case["ground_truth"] for x, y in external)
        missing["ce_winner_with_external_successor"] += any(
            x == candidates[p["scores"]["ce"].index(max(p["scores"]["ce"]))] for x, y in external)
        born = [int(records[i]["created_day"]) for i in candidates]
        until = [last_date(records[i]) for i in candidates]
        validate(until == p["last"] and born == p["born"] and day == p["today"], "Date mismatch")
        validate(historical(case["query"]) == p["past"], "Historical intent mismatch")
        converted.append(Inputs(tuple(p["scores"]["ce"]), tuple(born), tuple(until),
                                day, tuple(sorted(present)), p["past"]))
    return converted, dict(missing)


def sources(base, data_path, run):
    plan, extra = read(base / "plan.json"), read(base / "post_hoc.json")
    validate(digest(base / "plan.json") == extra["declared_plan_sha256"], "Plan drift")
    paths = {"panel": run / "panels.jsonl", "summary": run / "scored/summary.json"}
    for key, path in paths.items():
        validate(digest(path) == extra[key + "_sha256"], "Frozen R02 output drift")
    validate(digest(data_path) == plan["data_sha256"], "Public artifact drift")
    data = read(data_path)
    primary = read(paths["summary"])
    validate(primary["config"]["data"] == plan["data_sha256"] and
             primary["panel_sha"] == extra["panel_sha256"] and
             primary["config"]["seeds"] == plan["seeds"], "Frozen configuration mismatch")
    panels = list(map(json.loads, paths["panel"].read_bytes().splitlines()))
    cases = data["cases"]
    records = {r["mem_id"]: r for r in data["memories"]}
    validate(len(records) == len(data["memories"]) == 1393 and len(cases) == 466, "Shape mismatch")
    validate(len(panels) == len(cases) * len(plan["seeds"]), "Panel count mismatch")
    edges, link_report = pair_edges(records)
    generations = {}
    for seed in plan["seeds"]:
        rows = [p for p in panels if p["seed"] == seed]
        generations[seed] = checked_seed(records, cases, edges, rows, seed)
    files = ["plan.json", "post_hoc.json", "audit.py", "rules.py", "checks.py"]
    metadata = dict(sources={name: digest(base / name) for name in files},
                    original_config=primary["config"], panel_sha=primary["panel_sha"],
                    main_score_sha=primary["score_sha"], summary_sha=extra["summary_sha256"],
                    cases=overlap(cases), graph=link_report)
    return cases, generations, panels, primary["by_seed"], metadata
