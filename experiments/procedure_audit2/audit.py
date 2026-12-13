"""Second, aggregate-only audit of scored R14P-3 reports. No dataset access.

Usage: python -I -B -S experiments/procedure_audit2/audit.py dev
Use 'released --help' for a previously authorised unified score export.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import re
from statistics import fmean
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from measures import FINAL, METRICS, N, ORDERS, PRE, check, count, paired, rate

DEV = {
    "v3-all": "ca01348ca5dd6beff9c7eddd9510af22e816d09c6e1b1b5d9d530bee0a10dfea",
    "v3-paired": "a712c3c9a3d144fc92fe3df57b51cd9f524b3cff66bbd2391d4b6b9e340fd28e",
    "v2-D": "24a0d786a97035aa1d4abd10ba93adccfdf9bec477d8af24bc35b835f1d7a453",
    "all": "9507ecaaa905c8ffce325ae39d532ee3ba3f19583590f82ffb7a48b456b16dcd",
}
COST = ("attempts", "http_200", "complete_usage", "prompt", "output", "unknown_usage")
KEY = re.compile("[a-z][a-z0-9_]{0,63}")


def read(path, expected, *, lf=False):
    def unique(items):
        check(len(items) == len(dict(items)), "Duplicate JSON keys")
        return dict(items)
    check(re.fullmatch("[0-9a-f]{64}", expected) and path.suffix == ".json" and
          not path.is_symlink() and path.is_file() and path.stat().st_size <= 64_000_000,
          "Expected a pinned JSON report")
    data = path.read_bytes()
    if lf:
        data = data.replace(b"\r\n", b"\n")
    check(sha256(data).hexdigest() == expected, "Wrong file digest")
    def reject(token):
        raise ValueError("Invalid JSON number " + token)
    return json.loads(data, object_pairs_hook=unique, parse_constant=reject)


def distinct(values):
    check(type(values) is list and values and len(set(values)) == len(values),
          "Expected a nonempty list without duplicates")


def total(rows):
    rows = list(rows)
    return {k: sum(r[k] for r in rows) for k in (*COST, "milliseconds")}


def compare(a, b, *, time_tol=0.0001):
    check(all(isclose(a[k], b[k], rel_tol=0, abs_tol=1e-5) for k in COST)
          and isclose(a["milliseconds"], b["milliseconds"], rel_tol=0, abs_tol=time_tol),
          "Ledger identity violated")


def meter(data, proof=None):
    result = {k: data[k] for k in COST if k != "unknown_usage"}
    check(all(map(count, result.values())) and result["attempts"] >= max(result["http_200"],
          result["complete_usage"]) and type(data["seconds"]) in (int,float)
          and 0 <= data["seconds"] < float("inf"), "Invalid HTTP counts")
    if "finish" in data:
        check(all(map(count,data["finish"].values())) and sum(data["finish"].values()) == result["attempts"],
              "Inconsistent termination tallies")
    result.update(unknown_usage=result["attempts"] - result["complete_usage"],
                  milliseconds=round(data["seconds"] * 1000, 6))
    if proof is not None:
        compare(result, proof, time_tol=0.501)  # score.py rounds seconds to 0.001.
        result["milliseconds"] = proof["milliseconds"]
    return result


def arm_cost(row, ledger, cap):
    stages = {"extraction": row["extraction"], "editor": row["editor"]}
    expected = {k: None for k in (*stages, *ORDERS)}
    if ledger is not None:
        expected.update({k: ledger[k] for k in stages}, **ledger["readers"])
    for order in ORDERS:
        stages[order] = row["outcomes"][order]["reader"]
    tally = {k: meter(data, expected[k]) for k, data in stages.items()}
    check(tally["extraction"]["attempts"] <= 99 and all(tally[o]["attempts"] <= N for o in ORDERS),
          "Attempt limits exceeded")
    check(cap in ("cap", "native") and (cap == "native" or tally["editor"]["attempts"] <= 99),
          "Wrong editor budget")
    failures = sum(row["editor_errors"].values())
    check(count(row["changes"]) and count(row["editor_windows"]) and
          all(map(count, row["editor_errors"].values())) and
          row["changes"] + failures <= row["editor_windows"], "Impossible change count")
    result = dict(stages=tally, logical=total(tally.values()), editor_failures=failures,
                  editor_windows=row["editor_windows"], editor_changes=row["changes"])
    if ledger is not None:
        compare(result["logical"], ledger["logical"])
        check(ledger["editor_cap"] == (99 if cap == "cap" else None)
              and ledger["failed_edits"] == failures
              and all(ledger["failed_reads"][o] == row["outcomes"][o]["metrics"]["invalid"]
                      for o in ORDERS), "Failure count mismatch")
        missing = ledger["slots_without_http"]
        bad = ledger["failed_extractions"]
        check(count(missing) and count(bad) and bad <= 99, "Invalid failure counts")
        extracted = tally["extraction"]["attempts"]
        no_read = sum(N - tally[o]["attempts"] for o in ORDERS)
        no_extract = 99 - extracted if extracted or bad else 0
        no_edit = missing - no_read - no_extract
        check(no_extract <= bad and all(N - tally[o]["attempts"] <= ledger["failed_reads"][o]
                                         for o in ORDERS)
              and max(0, row["editor_windows"]-tally["editor"]["attempts"]) <= no_edit <= failures,
              "Unaccounted zero-HTTP slot")
        check(all(ledger["amortized"][k] >= 0 for k in (*COST, "milliseconds")),
              "Negative allocation")
        result.update(amortized={k: ledger["amortized"][k] for k in (*COST, "milliseconds")},
                      failed_extractions=ledger["failed_extractions"],
                      slots_without_http=ledger["slots_without_http"])
    return result


def job_summary(report, proof=None):
    run, arms = report["run"], report["algorithms"]
    check(run["sessions"] == 99 and sorted(run["orders"]) == sorted(ORDERS)
          and report["archive"] == run["archive"], "Run structure differs")
    check(arms and all(KEY.fullmatch(a) for a in arms), "Invalid arm IDs")
    if proof is not None:
        check(set(proof["arms"]) == set(arms) and proof["slots_per_order"] == N
              and proof["sessions"] == 99, "Incorrect job scope")
    results = {}
    c = None
    for arm, row in arms.items():
        m = paired(row)
        this = m["orders"]["forward"]["denominators"]["cs"]
        check(c in (None, this), "CS denominator changed across arms")
        c = this
        ledger = None if proof is None else proof["arms"][arm]
        results[arm] = dict(**m, cost=arm_cost(row, ledger, run["cap"]))
    physical = meter(report["distinct_http_for_selected"], None if proof is None else proof["physical"])
    logical = total(r["cost"]["logical"] for r in results.values())
    # The development exports round every independent stage to the nearest
    # second/1000. The preflight instead records milliseconds per group.
    slack = (4*len(arms)+1) * (0.001 if proof else 0.501)
    check(all(physical[k] <= logical[k] for k in COST) and
          physical["milliseconds"] <= logical["milliseconds"] + slack,
          "More physical than logical usage")
    if proof is not None:
        compare(logical, proof["logical"])
        compare(total(r["cost"]["amortized"] for r in results.values()), physical)
    check(len({r["joint_from_scorer"] for r in results.values()}) == 1, "Partial joint reporting")
    return dict(arms=results, logical=logical, physical=physical, context_pairs=c)


def validate_suite(plan, proof, release, plan_sha, proof_sha):
    """Post-scoring structural checks. Does not replace suite.py's raw-file preflight."""
    check(plan["format"] == "R14P-3" and release["plan_sha256"] == proof["plan_sha256"] == plan_sha
          and release["proof_sha256"] == proof_sha, "Broken chain of receipts")
    for k in ("actors", "seeds", "orders"):
        distinct(plan[k])
    actors, seeds = plan["actors"], plan["seeds"]
    check(set(actors) == set(plan["archives"]) and all(KEY.fullmatch(a) for a in actors)
          and set(plan["orders"]) == set(ORDERS) and all(map(count, seeds)),
          "Unregistered actors, seeds or orders")
    distinct(list(plan["archives"].values()))
    profiles = [(p["model"], p["budget"]) for p in plan["profiles"]]
    distinct(profiles)
    check({m for m, _ in profiles} == set(plan["models"]) and
          all(KEY.fullmatch(m) for m in plan["models"]), "Wrong model scope")
    distinct(list(plan["models"].values()))
    frozen = {(x["model"], x["cap"], x["seed"]): x for x in plan["allowed"]}
    check(len(frozen) == len(plan["allowed"]) == len(profiles)*len(seeds), "Wrong frozen matrix")
    expected = {}
    union = []
    for p in plan["profiles"]:
        model, cap, arms = p["model"], p["budget"], p["arms"]
        distinct(arms)
        union.extend(a for a in arms if a not in union)
        for seed in seeds:
            base = frozen[plan["models"][model], cap, seed]
            check(all(base[k] == plan[k] for k in ("output", "guide_limit", "observer", "reader",
                                                    "orders", "server")), "Profile drift")
            for actor in actors:
                name = f"{actor}--{model}--{cap}--s{seed}"
                expected[name] = (actor, model + ":" + cap, seed, arms,
                                  dict(base, archive=plan["archives"][actor]))
    check(union == plan["arms"] and set(expected) == set(proof["jobs"]) == set(release["reports"]),
          "Missing, extra or substituted job")
    jobs = {}
    identity = {}
    scorers = set()
    for name, (actor, profile, seed, arms, base) in expected.items():
        report = release["reports"][name]
        scorers.add(report["scorer_sha256"])
        run = report["run"]
        check(set(report["algorithms"]) == set(arms) and all(run[k] == v for k, v in base.items()),
              "Arm set or run differs from registration")
        summary = job_summary(report, proof["jobs"][name])
        view = tuple(run[k] for k in ("visible", "probe_sha", "sessions", "messages",
                                     "original_chars", "view_chars")) + (summary["context_pairs"],)
        check(identity.setdefault(actor, view) == view, "Input or denominator drift for one actor")
        jobs[name] = dict(actor=actor, profile=profile, seed=seed, **summary)
    check(len(scorers) == 1 and re.fullmatch("[0-9a-f]{64}", next(iter(scorers))),
          "Missing or inconsistent scorer identity")
    check(len({row["joint_from_scorer"] for job in jobs.values() for row in job["arms"].values()}) == 1,
          "Mixed versions of joint reporting")
    for field in ("physical", "logical"):
        compare(total(job[field] for job in jobs.values()), proof[field])
    return jobs


def components(row):
    """Order means for a single actor, seed and method. Do not mix profiles."""
    result = {}
    for k in METRICS:
        hits = [trial["hits"][k] for trial in row["orders"].values()]
        n = row["orders"]["forward"]["denominators"][k]
        result[k] = rate(sum(hits), 2*n)
    for k in (*METRICS, "changed_post", "other_final"):
        n = {**row["orders"]["forward"]["denominators"], "changed_post":PRE, "other_final":FINAL-PRE}[k]
        low, high = row["robust"][k]
        result["both_" + k + "_lo"] = rate(low, n)
        result["both_" + k + "_hi"] = rate(high, n)
    for o in ORDERS:
        result["psa_" + o] = row["orders"][o]["hits"]["psa"] / FINAL
    result["changed_post"] = sum(t["change_post_hits"] for t in row["orders"].values())/(2*PRE)
    result["other_final"] = sum(t["other_final_hits"] for t in row["orders"].values())/(2*(FINAL-PRE))
    result["order_change"] = row["sensitivity"]["psa"]["change_rate"]
    result["invalid_final"] = sum(t["invalid_final"] for t in row["orders"].values())/(2*FINAL)
    return result


def mean_rows(rows):
    rows = list(rows)
    return {k: fmean(vals) if (vals := [r[k] for r in rows if r[k] is not None]) else None
            for k in rows[0]}


def contrast(per_actor, candidate, reference):
    result = {}
    for k in ("psa", "psa_forward", "psa_reverse", "cs", "pet", "pre", "changed_post",
              "other_final", "order_change", "invalid_final"):
        diffs = {a: rows[candidate][k] - rows[reference][k] for a, rows in per_actor.items()
                 if rows[candidate][k] is not None and rows[reference][k] is not None}
        x = list(diffs.values())
        loo = [fmean(x[:i] + x[i+1:]) for i in range(len(x))] if len(x) >= 2 else []
        nonzero = sum(abs(v) > 1e-10 for v in x)
        result[k] = dict(per_actor=diffs, n=len(x), mean=fmean(x) if x else None,
                         minimum_two_sided_sign_p=(2/2**nonzero if nonzero else None),
                         above=sum(v > 1e-10 for v in x), below=sum(v < -1e-10 for v in x),
                         ties=sum(abs(v) <= 1e-10 for v in x),
                         leave_one_out_range=[min(loo), max(loo)] if loo else None)
    for k in (*METRICS, "changed_post", "other_final"):
        lo, hi = "both_" + k + "_lo", "both_" + k + "_hi"
        span = {a: [rows[candidate][lo]-rows[reference][hi], rows[candidate][hi]-rows[reference][lo]]
                for a, rows in per_actor.items() if rows[candidate][lo] is not None
                and rows[reference][lo] is not None}
        result["both_" + k] = dict(per_actor=span, n=len(span),
            mean_bounds=[fmean(v[j] for v in span.values()) for j in (0, 1)] if span else None)
    return result


def summarize(jobs, contrasts):
    profiles = {}
    used = set()
    for profile in sorted({job["profile"] for job in jobs.values()}):
        batch = [job for job in jobs.values() if job["profile"] == profile]
        arms = sorted(batch[0]["arms"])
        people = {}
        for actor in sorted({j["actor"] for j in batch}):
            groups = [j for j in batch if j["actor"] == actor]
            people[actor] = {arm: mean_rows(components(j["arms"][arm]) for j in groups)
                             for arm in arms}
        means = {arm: mean_rows(person[arm] for person in people.values()) for arm in arms}
        for arm in arms:
            pairs = [t for j in batch for t in j["arms"][arm]["orders"].values()]
            means[arm]["cs_micro"] = rate(sum(t["hits"]["cs"] for t in pairs),
                                           sum(t["denominators"]["cs"] for t in pairs))
        pairs = {}
        for comparison in contrasts:
            left, right = comparison.split(":")
            check(left != right, "Self-comparison")
            if left in arms and right in arms:
                pairs[comparison] = contrast(people, left, right)
                used.add(comparison)
        profiles[profile] = dict(actors=len(people), actors_with_cs=sum(
            r[arms[0]]["cs"] is not None for r in people.values()), per_actor=people,
            macro=means, contrasts=pairs)
    check(used == set(contrasts), "Requested comparison absent from every profile")
    return dict(jobs=jobs, profiles=profiles, physical=total(j["physical"] for j in jobs.values()),
                logical=total(j["logical"] for j in jobs.values()))


def dev(snapshot):
    path = HERE.parents[1] / "results/r14p" / f"r14p-user_a-q4-{snapshot}.json"
    report = read(path, DEV[snapshot], lf=True)
    return {"user_a": dict(actor="user_a", profile="q4:"+report["run"]["cap"],
                           seed=report["run"]["seed"], **job_summary(report))}


def validate_receipt(args, plan, report):
    """Check the all-group receipt against externally supplied artifact digests."""
    if args.proof.with_name(args.proof.name + ".pending").exists():
        raise ValueError("Unresolved scoring attempt")
    receipt = args.receipt or args.proof.with_name(args.proof_sha256 + ".released.json")
    check(receipt.is_file() and not receipt.is_symlink() and receipt.suffix == ".json"
          and receipt.stat().st_size <= 4096, "Missing or invalid final receipt")
    expected = dict(plan_sha256=args.plan_sha256, proof_sha256=args.proof_sha256,
                    report_sha256=args.report_sha256)
    # Original suite exports JSON sorted with one terminal LF. Accept a native
    # CRLF checkout of this auxiliary receipt only. Three main IDs are byte pins.
    canonical = (json.dumps(expected, sort_keys=True, separators=(",",":")) + "\n").encode()
    check(receipt.read_bytes().replace(b"\r\n", b"\n") == canonical,
          "Release receipt differs from the supplied three SHA-256 IDs")
    expected_scorer = plan["controls"]["procedure_replay/score.py"]
    reported = {r["scorer_sha256"] for r in report["reports"].values()}
    check(len(reported) == 1, "Mixed scorer versions")
    normalized = next(iter(reported))
    if normalized != expected_scorer:
        # Plan pins raw source bytes. The scorer pins LF-normalized bytes.
        path = args.scorer or (HERE.parent / "procedure_replay/score.py")
        check(path.name == "score.py" and path.is_file() and not path.is_symlink()
              and path.stat().st_size <= 1_000_000, "Need a frozen score.py for line-ending conversion")
        lf = path.read_bytes().replace(b"\r\n",b"\n")
        check(sha256(lf).hexdigest() == normalized and
              sha256(lf.replace(b"\n",b"\r\n")).hexdigest() == expected_scorer,
              "Scoring source differs from registration")
    return sha256(canonical).hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    for mode in ("dev", "released"):
        p = modes.add_parser(mode)
        p.add_argument("--out", type=Path, help="Write once to a new JSON file instead of stdout")
        p.add_argument("--match", type=Path, help="Compare against an earlier aggregate audit file")
        p.add_argument("--contrast", action="append", default=[], metavar="CANDIDATE:REFERENCE")
        if mode == "dev":
            p.add_argument("--snapshot", choices=tuple(DEV), default="v2-D")
        else:
            for kind in ("plan", "proof", "report"):
                p.add_argument("--" + kind, type=Path, required=True)
                p.add_argument("--" + kind + "-sha256", required=True)
            p.add_argument("--released", action="store_true", required=True)
            p.add_argument("--require-joint", action="store_true")
            p.add_argument("--receipt", type=Path, help="Final suite receipt, defaults to proof folder")
            p.add_argument("--scorer", type=Path, help="Registered score.py to resolve differing line endings")
    a = cli.parse_args()
    if a.mode == "dev":
        jobs = dev(a.snapshot)
        provenance = {"snapshot": a.snapshot, "lf_sha256": DEV[a.snapshot]}
    else:
        plan = read(a.plan, a.plan_sha256)
        proof = read(a.proof, a.proof_sha256)
        report = read(a.report, a.report_sha256)
        check(set(plan["actors"]) == {"user_b", "user_c", "user_d"},
              "Expected the entire three-person public transfer study")
        receipt_sha = validate_receipt(a, plan, report)
        jobs = validate_suite(plan, proof, report, a.plan_sha256, a.proof_sha256)
        if a.require_joint:
            check(all(x["joint_from_scorer"] for j in jobs.values() for x in j["arms"].values()),
                  "Missing independently scored joint counts")
        provenance = {k: getattr(a, k) for k in ("plan_sha256", "proof_sha256", "report_sha256")}
        provenance["receipt_lf_sha256"] = receipt_sha
    result = summarize(jobs, a.contrast)
    body = json.dumps(dict(scope=a.mode, inputs=provenance, **result),
                      sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    if a.match and a.match.read_bytes().replace(b"\r\n",b"\n") != body.encode():
        raise ValueError("Different aggregated audit output")
    if a.out:
        with a.out.open("xb") as handle:
            handle.write(body.encode())
    if not a.out and not a.match:
        print(body,end="")
    else:
        print("aggregated audit", sha256(body.encode()).hexdigest(), "jobs", len(jobs))


if __name__ == "__main__":
    main()
