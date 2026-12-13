"""Reproduce the R24 audit from the repository root. Development data only.

    python -I -B -S experiments/consent_lit/review.py

--create is for recording a fresh, previously nonexistent audit once. The
default compares against the saved evidence, including the earlier dev_check.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SAVED = HERE / "audit.json"
sys.path.insert(0, str(ROOT))
from experiments.consent_lit import (audit_prefix, check_dev, oracle, tariff_check,
                                     test_guards, test_prefix, trace_claims)


def sources():
    files = ("audit_prefix.py", "trace_claims.py", "oracle.py", "tariff_check.py",
             "review.py", "test_guards.py", "test_prefix.py", "dev_check.json")
    paths = [HERE / f for f in files]
    return {**check_dev.stamps(), **{
        p.relative_to(ROOT).as_posix(): sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for p in paths}}


def validate(original, current, independent, trace):
    for name in ("active", "coin"):
        reference = original["results"][name].copy()
        new = current[name].copy()
        # Wall-time is machine-dependent. Do not silently ignore any other key.
        timing = "wall_us_per_prefix_update"
        assert reference.pop(timing) > 0 and new.pop(timing) > 0
        assert new == reference, f"Changed development audit for {name}"
        direct = independent[name]
        old, shadow = direct["flow"], direct["prefix_if_reused"]
        totals = direct["totals"]
        assert totals["participants"] == new["users"] == 64
        assert totals["claim_matches"] == new["views"] == 8192
        assert totals["randomized_days"] == new["randomized"]
        assert old.get("days", 0) == new["actual_claim_days"]
        assert old.get("wrong", 0) == new["actual_wrong_days"]
        assert old["users_claimed"] == new["claim_users"]
        assert shadow.get("days", 0) == new["hypothetical_prefix_days"]
        assert shadow.get("wrong", 0) == new["hypothetical_prefix_wrong_days"]
        assert shadow["users_claimed"] == new["hypothetical_prefix_claimants"]
        assert new["prefix_alarm_users"] <= totals["feasible_path_ever_above"]
        if name == "coin":
            for j, counts in zip(("actual_flow", "hypothetical_prefix"), (old, shadow), strict=True):
                t = trace[j]
                for a, b in (("days", "days"), ("wrong", "wrong"),
                             ("first_correct", "correct_first"),
                             ("wrong_all_previous_trials_agreed", "all_old_trials_agree"),
                             ("wrong_and_opposite", "opposite"),
                             ("wrong_after_correct_first", "after_correct_first"),
                             ("wrong_no_budget_left", "after_budget_exhausted"),
                             ("first_by_person_context_direction", "first_channels")):
                    assert t[a] == counts[b]
                assert t["first_clean"] == counts["first_channels"]


def run():
    prior = sources()
    original = json.loads((HERE/"dev_check.json").read_text(encoding="utf8"))
    assert original["source"] == check_dev.stamps()
    assert original["split"] == "dev" and original["seed"] == 2026
    loader = unittest.defaultTestLoader
    suite = unittest.TestSuite(loader.loadTestsFromModule(m) for m in (test_prefix, test_guards))
    result = unittest.TextTestRunner().run(suite)
    if result.testsRun != 10 or result.skipped or not result.wasSuccessful():
        raise RuntimeError("Expected all ten independent state checks")
    prefix_math = audit_prefix.run()
    tariffs = tariff_check.review()
    current = {name: check_dev.evaluate(name) for name in ("active", "coin")}
    independent = oracle.review()
    trace = trace_claims.check()
    validate(original, current, independent, trace)
    if prior != sources():
        raise RuntimeError("Inputs changed during execution")
    return dict(scope="R24 synthetic dev only and separate mathematical examples", seed=2026,
                sources=prior, tests=result.testsRun, analytic=prefix_math, tariffs=tariffs,
                reconstructed=independent, trace=trace)


def main():
    if not __debug__:
        raise RuntimeError("Assertions are required for this verifier")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    if args.create and SAVED.exists():
        parser.error("Recorded audit already exists")
    if not args.create and not SAVED.is_file():
        parser.error("Recorded audit is missing")
    observations = run()
    if args.create:
        with SAVED.open("x", encoding="utf8", newline="\n") as f:
            json.dump(observations, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
    if json.loads(SAVED.read_text(encoding="utf8")) != observations:
        raise RuntimeError("Disagreement with the recorded R24 audit")
    print("Verified R24 development records, source hashes and mathematical cases.")
    print(json.dumps(observations["reconstructed"]["coin"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
