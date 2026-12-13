"""Read only the fixed R14P-3 plan and its label-free aggregate cost receipt.

The suite owns verification of raw HTTP records. This second check depends only
on its published preflight totals and does not import any replay, model, corpus
or scorer module. Use the pre-registered plan hash even on a fresh checkout.
"""
from __future__ import annotations

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from audit import COST, ORDERS, N, check, compare, count, read, total

PLAN = HERE.parents[1] / "procedure_suite" / "registered.json"
PIN = "301a60eaed5b28ca376ead892ec6645bfa2202c82a3c2bd6ec0b451c0736a655"
OFFICIAL = ("prompt_memory1", "prompt_memory7", "gradient7", "metaprompt7",
            "metaprompt_one7", "metaprompt_two7")
NATIVE = ("prompt_memory7", "gradient7", "metaprompt7", "metaprompt_two7")
RAW_EDITS = {"plain1", "plain7", *OFFICIAL}
FILTERED_EDITS = {"pid_prompt", "signal_plain7", "signal_prompt_memory7",
                  "signal_gradient7", "signal_metaprompt7"}


def jobs(plan):
    for who in plan["actors"]:
        for p in plan["profiles"]:
            for seed in plan["seeds"]:
                yield f"{who}--{p['model']}--{p['budget']}--s{seed}", p


def cost(row, *, split=False):
    check(set(row) == {*COST, "milliseconds"}, "Unexpected cost fields")
    for key, value in row.items():
        if split or key == "milliseconds":
            check(type(value) in (int, float) and isfinite(value) and value >= 0,
                  "Expected nonnegative finite costs")
        else:
            check(count(value), "Expected integer HTTP and token counts")
    check(row["attempts"] >= row["http_200"]
          and abs(row["complete_usage"] + row["unknown_usage"] - row["attempts"]) < 1e-6,
          "Inconsistent HTTP counts")
    return row


def arm_proof(arm, record, capped):
    # All registered chat histories have 99 visible steps. A read failure may
    # be local, so a zero-HTTP slot is allowed only when explicitly accounted.
    extracts = arm not in RAW_EDITS | {"none", "fewshot"} and not arm.startswith("log_")
    edits = arm in RAW_EDITS | FILTERED_EDITS
    ext, edit = cost(record["extraction"]), cost(record["editor"])
    cost(record["amortized"], split=True)
    readers = record["readers"]
    failed = record["failed_reads"]
    check(set(readers) == set(failed) == set(ORDERS), "Missing order")
    check(record["editor_cap"] == (99 if capped else None), "Wrong cap")
    check(all(count(record[k]) for k in ("failed_extractions", "failed_edits", "slots_without_http")),
          "Invalid failure counts")
    check(ext["attempts"] <= 99 * extracts and record["failed_extractions"] <= 99 * extracts,
          "Unexpected extraction")
    check(edits or (edit["attempts"] == record["failed_edits"] == 0), "Unexpected edit")
    check(not capped or ext["attempts"] + edit["attempts"] <= 99, "Joint cap exceeded")
    check(not edits or record["failed_edits"] <= 99, "Too many failed edits")
    zero = 99 * extracts - ext["attempts"]
    check(zero <= record["failed_extractions"], "Unexplained extraction shortfall")
    for order in ORDERS:
        calls = cost(readers[order])["attempts"]
        check(count(failed[order]) and 0 <= N - calls <= failed[order] <= N, "Wrong reader ledger")
        zero += N - calls
    check(zero <= record["slots_without_http"] <= zero + record["failed_edits"],
          "Unexplained missing requests")
    compare(total([ext, edit, *readers.values()]), cost(record["logical"]))
    return extracts


def inspect(plan, proof):
    expected = dict(jobs(plan))
    check(proof["plan_sha256"] == PIN and len(expected) == 12 and
          set(proof["jobs"]) == set(expected), "Wrong registration or incomplete proof")
    hashes = set()
    missing = 0
    for key, p in expected.items():
        job = proof["jobs"][key]
        digest = job["files_sha256"]
        check(re.fullmatch("[0-9a-f]{64}", digest) and digest not in hashes,
              "Missing or repeated job fingerprint")
        hashes.add(digest)
        arms = job["arms"]
        check(set(arms) == set(p["arms"]) and job["sessions"] == 99 and job["slots_per_order"] == N,
              "Wrong condition set or denominator")
        shared = None
        for arm, record in arms.items():
            missing += record["slots_without_http"]
            if arm_proof(arm, record, p["budget"] == "cap"):
                fmt = record["extraction"], record["failed_extractions"]
                check(shared is None or fmt == shared, "Shared extractor totals differ")
                shared = fmt
        compare(total(r["logical"] for r in arms.values()), cost(job["logical"]))
        compare(total(r["amortized"] for r in arms.values()), cost(job["physical"]))
        check(all(job["physical"][k] <= job["logical"][k] for k in COST), "Inconsistent physical cost")
    for k in ("physical", "logical"):
        compare(total(j[k] for j in proof["jobs"].values()), cost(proof[k]))
    return dict(jobs=len(expected), conditions=sum(len(p["arms"]) for p in expected.values()),
                logical=proof["logical"], physical=proof["physical"], logical_slots_without_http=missing)


def scrutinize(path, digest):
    plan = read(PLAN, PIN)
    proof = read(path, digest)
    summary = inspect(plan, proof)
    return plan, proof, summary


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--proof", type=Path, required=True)
    cli.add_argument("--proof-sha256", required=True)
    args = cli.parse_args()
    _, _, summary = scrutinize(args.proof, args.proof_sha256)
    check(not any(args.proof.with_name(name).exists() for name in (
        args.proof.name + ".pending", args.proof_sha256 + ".started", args.proof_sha256 + ".released.json"
    )), "Scoring already started")
    print(json.dumps(dict(plan_sha256=PIN, proof_sha256=args.proof_sha256,
                          verifier_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                          **summary), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
