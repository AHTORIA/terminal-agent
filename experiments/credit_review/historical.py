"""Verify both archived numerical records without loading any project implementation.

This checks provenance and analytical references. It does not reconstruct or run
a historical executable. For a fresh implementation audit use review.py instead.
"""
from __future__ import annotations

from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from math import comb, prod
from pathlib import Path

SNAPSHOT = "731392e36e88490b4e253f8c210a80fb5417aebd242107d553cf670585f7b6a7"
TARGET = "729f13491f15388f609d98e6e127cfc9cc755564073915a17452a277e7745a68"
CORRECTED = "20a45fea96b0a88f7fff1800a73c99c4a642a91566f64eca1ab673e92fb46344"
NEW_SNAPSHOT = "f94df73ed56ff5a6982235aa49e00c1d3e89294a12c889da7ae9898eac1c7f03"


def odds_reference(hazard, gain, path):
    # Bayes update in full odds coordinates, independent of the score oracle
    # and of any floating-point log/atanh implementation.
    h, g, odds = F(hazard), F(gain), F(1)
    for u in path:
        odds = ((1-h)*odds + h) / (h*odds + (1-h))
        odds *= (1+g*F(u)) / (1-g*F(u))
    return (odds-1)/(odds+1)


def audit():
    if not __debug__:
        raise RuntimeError("Run without -O")
    raw = Path(__file__).with_name("review.json").read_text(encoding="utf-8").encode()
    assert sha256(raw).hexdigest() == SNAPSHOT
    d = json.loads(raw)
    assert d["source_sha256_lf"] == TARGET
    raw2 = Path(__file__).with_name("review_compensated.json").read_text(encoding="utf-8").encode()
    assert sha256(raw2).hexdigest() == NEW_SNAPSHOT
    new = json.loads(raw2)
    assert new["source_sha256_lf"] == CORRECTED
    for k in ("exhaustive", "crossings", "witness", "rejected_inputs"):
        assert new[k] == d[k]
    grid = d["exhaustive"]
    # 4 hazards, 2 gains, 6 symbols and 16 distinct symbol/score pairs.
    assert grid["prefix_parameter_cases"] == 8*sum(6**n for n in range(4))
    assert grid["prefix_budget_cases"] == 4*grid["prefix_parameter_cases"]
    assert grid["exact_paths"] == 8*sum(16**n for n in range(4))
    assert max(grid["max_abs_log_wealth_error"], grid["max_abs_score_error"]) < 1e-12
    tails = (-.3753986374844761, -.49111078693880017, -.5958239985964462,
             -.5394580761544497, -.9942241667945698, -.9994210901840542)
    paths = [[1]*19, *([1]*15+[-1]*n+[u] for n, u in zip((8, 10, 12, 14, 14, 14), tails)),
             [.999999995, -.99999999, -.20000000555271374],
             [1]*20+[-1]*20+[.9694638694638672]]
    assert len(paths) == len(d["stress"])
    assert len(paths) == len(new["stress"])
    for path, rec, updated in zip(paths, d["stress"], new["stress"]):
        assert rec["n"] == len(path)
        exact = odds_reference(rec["hazard"], rec["gain"], path)
        assert float(exact) == rec["exact_rounded"]
        assert abs(rec["score"]-float(exact)) < 1e-12
        assert rec["legacy_score"] == "math domain error" or rec["legacy_score"]*exact < 0
        for k in ("n", "hazard", "gain", "legacy_score", "exact_rounded"):
            assert updated[k] == rec[k]
        assert abs(updated["score"]-float(exact)) < 1e-12
        assert updated["abs_log_error"] < 1e-12 and updated["log_abs_below_1e_12"]
    assert sum(not rec["log_abs_below_1e_12"] for rec in d["stress"]) == 1
    assert odds_reference(0, .8, [1]*150+[.5]*150+[-1]*150+[-.5]*150) == 0
    tie = d["long_tie"]
    assert tie["exact_score"] == 0 and tie["measured_score"] < -1e-12
    assert tie["direction"] == 0 and tie["tie_recognized"] is False
    assert new["long_tie"]["measured_score"] == 0
    assert new["long_tie"]["direction"] is None and new["long_tie"]["tie_recognized"]

    crossed = [0, 0, 0]
    for signs in product((-1, 1), repeat=9):
        hits = [any(prod(5+4*u*direction for u in signs[:i]) >= 20*5**i
                    for i in range(1, 10)) for direction in (-1, 1)]
        for i, hit in enumerate((*hits, any(hits))):
            crossed[i] += int(hit)
    assert crossed == d["crossings"]["symmetric_9_step_crossings"]
    tail = sum(comb(41, k) for k in range(42) if 36**k*16**(41-k) >= 80*25**41)
    assert F(tail, 2**41) == F(d["crossings"]["lookahead"]["terminal_tail_fraction"])
    assert F(tail, 2**41) > F(1, 80)
    return {"archived_target": TARGET, "snapshot": SNAPSHOT, "reference_checks": "ok",
            "archived_log_absolute_failures": 1, "archived_tie_failure": True,
            "compensated_target": CORRECTED, "compensated_snapshot": NEW_SNAPSHOT,
            "compensated_log_absolute_failures": 0, "compensated_tie_failure": False}


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, indent=2))
