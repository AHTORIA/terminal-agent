"""Offline post-release analysis. Gate raw reads by frozen R28 hashes.

Reconstruct anonymous decisions from submitted files. Check all source-file
hashes, recompute counts and identify visible failure stages. This script
does not launch a model, alter scoring, or read any new evaluation set.
"""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from argparse import ArgumentParser
from pathlib import Path
import json
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rubric

PLAN = "381abe06b13af568e4ca04605006ed1525e87ce0524e7d25541cdd95d6d5a754"
SUMMARY = "2c61713e970e8e2003ec190e4229b24c8df94924f02be302b41dfe6464c8875b"
AGREEMENT = "050abb69bb28f35cf7d659176d79c868e800de51945e9678576f0e91572ac2b2"


def read(path, pin=None):
    data = path.read_bytes()
    if pin is not None and sha256(data).hexdigest() != pin:
        raise ValueError("Stale or modified " + path.name)
    return json.loads(data)


def reviewed(folder):
    reference = read(folder/"agreement.json", AGREEMENT)
    keys = read(folder/"owner.json", reference["key"])
    if keys["summary"] != SUMMARY or reference["summary"] != SUMMARY:
        raise ValueError("Mismatched blind packets")
    ratings = []
    for side in ("first", "second"):
        src = keys["review"][side]
        blank = read(folder/(side+".json"), src["blank_sha256"])
        filled = read(folder/(side+"-filled.json"), reference["submitted"][side])
        ratings.append(rubric.marked(src["identities"], blank, filled))
    if rubric.agreement(*ratings) != reference["ratings"]:
        raise ValueError("Mismatch in re-evaluation of submissions")
    return reference["ratings"], ratings


def stages(group, cases, raw):
    out, records = Counter(), []
    # Diagnostic only. This is a lexical trace through *logged* intermediate
    # values. A model may express the fact in other words. A matched string
    # need not identify the right person, time, polarity or version.
    for row in group:
        if "history" not in row["groups"] or row["task"] != "recall":
            continue
        uid, i = row["actor"], row["i"]
        current = raw[uid][i]
        term = cases[uid]["turns"][i]["anchor"]
        terms = [re.compile(p) for p in term.split("&&")]
        def hit(lines):
            return all(any(p.search(x["value"]) for x in lines) for p in terms)
        seen = hit([item for prior in raw[uid][:i] for item in prior.get("extracted", [])])
        retrieved = hit(current.get("retrieved", []))
        if row["passed"]:
            label = "passed"
        elif not row["delivered"]:
            label = "not_delivered"
        elif retrieved:
            label = "failed_with_lexical_hit"
        elif seen:
            label = "failed_after_extraction_hit"
        else:
            label = "no_lexical_hit"
        out[label] += 1
        records.append(dict(actor=uid, i=i, extracted_match=seen, retrieved_match=retrieved, label=label))
    return dict(counts=dict(out), cases=records)


def analyze(root, reviews):
    meta = read(root/"released.json")
    if meta["plan"] != PLAN or meta["summary_sha256"] != SUMMARY:
        raise ValueError("Requires released R28 archive")
    plan = read(root/"plan.json", PLAN)
    report = read(root/"summary.json", SUMMARY)
    ratings, votes = reviewed(reviews)
    src = HERE.parents[1]/"benchmarks"/"social"/"scenarios.jsonl"
    data = src.read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != plan["data"]:
        raise ValueError("Cases differ from registration")
    cases = {r["actor"]:r for r in map(json.loads, data.splitlines())}
    result = {}
    for job in plan["jobs"]:
        entry = report["reports"][job]
        originals = report["raw"][job]
        if read(root/(job+".done")) != originals or len(originals) != 26:
            raise ValueError("Run receipt changed")
        rows = {}
        for file, pin in originals.items():
            raw = read(root/job/file, pin)
            if file.startswith("case-"):
                rows[raw["actor"]] = raw["rows"]
        group = entry["rows"]
        if set(rows) != set(cases) or len(group) != 128:
            raise ValueError("Incomplete cases")
        counts = Counter()
        for r in group:
            uid, i = r["actor"], r["i"]
            turn = rows[uid][i]
            delivered = bool((turn.get("reply") or "").strip())
            if r["delivered"] != delivered or r["requests"] != len(turn.get("calls", [])):
                raise ValueError("Bad clock or delivery")
            counts["delivered"] += delivered
            counts["passed"] += r["passed"]
            counts["requests"] += r["requests"]
            if "focus" in r["groups"]:
                marks = [side[(job, uid, i)] for side in votes]
                if bool(marks[0]) != delivered or bool(marks[1]) != delivered:
                    raise ValueError("Wrong denominator")
                good = all(m.get("goal") == "yes" for m in marks)
                counts["focus"] += 1
                counts["goal_joint"] += good
                counts["rule_and_goal"] += good and r["passed"]
                counts["rule_only"] += not good and r["passed"]
                counts["goal_only"] += good and not r["passed"]
                counts["all_five"] += all(m and all(x == "yes" for x in m.values()) for m in marks)
        if (any(counts[k] != entry["groups"]["all"][k] for k in ["delivered","passed","requests"])
                or counts["focus"] != 48):
            raise ValueError("Counts changed")
        result[job] = dict(counts=dict(counts), groups=entry["groups"], tasks=entry["tasks"],
                           pairs={k:{a:b for a,b in v.items() if a!="records"}
                                  for k,v in entry["pairs"].items()}, blind=ratings[job],
                           diagnostic=stages(group, cases, rows))
    return dict(plan=PLAN, summary=SUMMARY, review=AGREEMENT, decisions=report["directional"],
                comparisons=report["comparisons"], results=result)


def main():
    p = ArgumentParser(description=__doc__)
    for arg in ("study", "reviews", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    args = p.parse_args()
    audit = analyze(args.study, args.reviews)
    for job, stats in audit["results"].items():
        print(job, stats["counts"], stats["diagnostic"]["counts"])
    data = (json.dumps(audit, ensure_ascii=False, sort_keys=True, allow_nan=False,
                       separators=(",",":")) + "\n").encode()
    with args.out.open("xb") as stream:
        stream.write(data)
    print("SHA-256", sha256(data).hexdigest())


if __name__ == "__main__":
    main()
