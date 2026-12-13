"""Private R31 design audit. Uses development observations and hand fixtures only."""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.observability import api, world
from benchmarks.observability.example import example


PUBLIC = {"query", "max_delay", "drift", "r_min", "r_max", "days", "reports"}
BEHAVIOR = {"day", "p", "action", "authorized", "can_verify", "q", "verified"}
NOTICE = {"day", "y", "sources", "hint"}


def wide(_):
    return dict(lo=-1., hi=1., estimate=0.)


def summary():
    records = api.evaluate("dev", {"abstain": wide})
    counts = Counter()
    for r in records:
        counts["records"] += 1
        counts["verified"] += r["n_verified"]
        counts["reports"] += r["n_reports"]
        counts["queries_with_no_effect"] += r["delta"] == 0
    return dict(counts=dict(counts), users=len({r["uid"] for r in records}),
                clusters=len({r["cluster"] for r in records}),
                digest=sha256(api.encode(records)).hexdigest())


class Generator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = world._plan("dev", False)
        cls.samples = [(case, key, side, cluster, uid, budget, *world._build(case, key, side, budget))
                       for _, case, key, side, cluster, uid, budget in cls.plan]

    def test_unique_keys_and_scope(self):
        self.assertEqual(len(self.samples), 120)
        self.assertEqual(len({row[4] for row in self.samples}), 40)
        self.assertEqual(len({row[3] for row in self.samples}), 32)
        self.assertEqual(len({row[0] for row in self.plan}), 120)
        self.assertTrue(all(len(key) == 32 for _, _, key, *_ in self.plan))
        for case, key, side, cluster, uid, budget, obs, truth in self.samples:
            self.assertEqual(set(obs), PUBLIC)
            self.assertEqual(obs["query"], len(obs["days"]))
            for d in obs["days"]:
                self.assertEqual(set(d), BEHAVIOR)
            self.assertEqual(obs["max_delay"], api.MAX_DELAY)
            self.assertTrue(all(set(r) == NOTICE for r in obs["reports"]))

    def test_all_arms_daywise_bounds_and_authorization(self):
        # Check both potential arms, including the arm that was not taken.
        for case, key, side, _, _, budget, obs, truth in self.samples:
            person = world._words(key, api.QUERY+1)
            means = [r[0] for r in truth["rows"]] + [truth["endpoint"]]
            self.assertTrue(all(0 < u < 1024 for pair in means for u in pair))
            drift = max(abs(a-b) for x, y in zip(means, means[1:]) for a, b in zip(x, y))
            good = drift <= case.speed
            for i, (d, (u, y, rates, _)) in enumerate(zip(obs["days"], truth["rows"], strict=True)):
                self.assertTrue(d["authorized"])
                self.assertEqual(d["day"], i)
                self.assertTrue(.25 <= d["p"] <= .75)
                self.assertEqual(d["q"], budget if d["can_verify"] else 0.)
                tape = world._words(key, i)
                self.assertEqual(d["action"], int(tape[2] < 1024*d["p"]))
                self.assertEqual(d["verified"], y if tape[3] < d["q"]*1024 else None)
                for a in (0, 1):
                    _, _, rates = world._measurement(case, person, i, a, u, tape)
                    good &= all(obs["r_min"] <= q <= obs["r_max"] for q in rates)
            self.assertEqual(good, case.valid)

    def test_passive_provenance_and_clock(self):
        support = Counter()
        for *_, obs, hidden in self.samples:
            observed = hidden["origins"]
            self.assertEqual(len(set(observed)), len(observed))
            expected = {i for i, (_, _, _, r) in enumerate(hidden["rows"])
                        if r is not None and r["day"] <= api.QUERY}
            self.assertEqual(set(observed), expected)
            self.assertEqual(obs["reports"], sorted(obs["reports"], key=lambda r: r["day"]))
            for origin, record in zip(observed, obs["reports"], strict=True):
                refs = record["sources"]
                self.assertIn(origin, refs)
                self.assertEqual(sorted(set(refs)), refs)
                self.assertTrue(1 <= len(refs) <= 5)
                self.assertTrue(all(1 <= record["day"]-j <= 5 and j >= 0 for j in refs))
                self.assertTrue(record["hint"] is None or record["hint"] in refs)
                self.assertEqual(record["y"], hidden["rows"][origin][1])
                self.assertEqual(record, hidden["rows"][origin][3])
                support[len(refs)] += 1
                support["wrong"] += record["hint"] is not None and record["hint"] != origin
                support["duplicate"] += obs["days"][origin]["verified"] is not None
                support["endpoint"] += record["day"] == api.QUERY
            for i, (_, _, _, r) in enumerate(hidden["rows"]):
                if r and r["day"] > api.QUERY:
                    self.assertGreater(i, api.QUERY-api.MAX_DELAY)
                    support["censored"] += 1
        self.assertTrue(all(support[k] for k in (1, 2, 3, 4, 5, "wrong", "duplicate", "endpoint", "censored")))

    def test_nested_budgets(self):
        by_uid = defaultdict(dict)
        for _, _, _, _, uid, budget, observation, hidden in self.samples:
            by_uid[uid][budget] = (observation, hidden)
        for variants in by_uid.values():
            self.assertEqual(set(variants), set(api.BUDGETS))
            a, b, c = [variants[p] for p in api.BUDGETS]
            self.assertEqual(a[1], b[1])
            self.assertEqual(a[1], c[1])
            self.assertEqual(a[0]["reports"], c[0]["reports"])
            for x, y, z in zip(a[0]["days"], b[0]["days"], c[0]["days"]):
                for key in BEHAVIOR - {"verified", "q"}:
                    self.assertEqual(x[key], y[key])
                    self.assertEqual(x[key], z[key])
                self.assertIsNone(x["verified"])
                self.assertTrue(y["verified"] is None or y["verified"] == z["verified"])

    def test_twin_coupling(self):
        pairs = defaultdict(dict)
        for case, key, side, cluster, _, budget, obs, hidden in self.samples:
            if case.channel == "mirror":
                pairs[cluster, budget][side] = (case, obs, hidden["endpoint"])
        self.assertEqual(len(pairs), 24)
        discriminated = 0
        for (_, budget), pair in pairs.items():
            case, obs, end = pair[1]
            _, alt, alt_end = pair[-1]
            self.assertEqual(end, alt_end[::-1])
            self.assertNotEqual(end[0], end[1])
            self.assertEqual(obs["reports"], alt["reports"])
            if not budget or case.shape == "gate":
                self.assertEqual(api.encode(obs), api.encode(alt))
            else:
                discriminated += obs != alt
        self.assertGreater(discriminated, 0)

    def test_grid_mirror_and_nonrandom_retention(self):
        case = next(row[0] for row in self.samples if row[0].channel == "mirror")
        other = next(row[0] for row in self.samples if row[0].channel == "slope")
        for arm in (0, 1):
            for positive in (229, 301, 512, 720, 810):
                tape = [0] * 20
                totals = Counter()
                for item in range(1024):
                    tape[4+arm] = item
                    y, r, rates = world._measurement(case, (0,)*20, 0, arm, (positive,)*2, tape)
                    totals[y, r] += 1
                self.assertEqual(totals[1, True], 160)
                self.assertEqual(totals[0, True], 160)
                self.assertEqual(totals[1, False] + totals[1, True], positive)
                self.assertEqual(totals[1, True]/positive, rates[1])
                self.assertEqual(totals[0, True]/(1024-positive), rates[0])
            for outcome in (0, 1):
                count = 0
                for item in range(1024):
                    tape[4+arm] = (1-outcome)*1023
                    tape[6] = item
                    y, sent, rates = world._measurement(other, (0,)*20, 0, arm, (512,)*2, tape)
                    self.assertEqual(y, outcome)
                    count += sent
                self.assertEqual(count/1024, rates[outcome])

    def test_manual_contract(self):
        obs = example()
        self.assertEqual(set(obs), PUBLIC)
        self.assertTrue(all(set(d) == BEHAVIOR for d in obs["days"]))
        self.assertTrue(all(set(r) == NOTICE for r in obs["reports"]))
        # Independent witness for capacity and the deliberately wrong hint.
        for source, y, notice in zip((0, 3, 1), (1, 0, 1), obs["reports"], strict=True):
            self.assertIn(source, notice["sources"])
            self.assertIn(obs["days"][source]["verified"], (None, y))
            self.assertEqual(notice["y"], y)

    def test_explicit_failure_and_copy_isolation(self):
        def break_it(obs):
            obs["days"].clear()
            raise RuntimeError("a message that should not be serialized")
        def after(obs):
            return dict(**wide(obs), meta=len(obs["days"]))
        timings = {}
        results = api.evaluate("dev", {"invalid": break_it, "good": after}, timings=timings)
        self.assertEqual(len(results), 120)
        self.assertTrue(all(r["predictions"]["good"]["meta"] == 256 for r in results))
        self.assertTrue(all(r["predictions"]["invalid"]["reason"] == "raised_RuntimeError" for r in results))
        self.assertEqual(len(timings["invalid"]), 120)

    def test_invalid_and_rejected_before_access(self):
        with patch.object(world, "_observations", side_effect=AssertionError("Forbidden")):
            with self.assertRaises(PermissionError):
                api.evaluate("test", {"wide": wide})
            with self.assertRaises(ValueError):
                api.evaluate("dev", {})
            with self.assertRaises(ValueError):
                api.evaluate("dev", {"bad": 1})
        for out in (None, {}, {"failed": True}, {"failed": False}, dict(lo=1, hi=0, estimate=.1),
                    dict(lo=-.4, hi=.4, estimate=True), dict(lo=-1, hi=1, estimate=float("nan")),
                    dict(lo=-1, hi=1, estimate=.2, meta={0}), dict(lo=-2, hi=1, estimate=0)):
            row = api.score(out, .4)
            self.assertEqual((row["failed"], row["width"], row["direction"]), (1, 2, 0))

    def test_score_boundary(self):
        x = api.score(dict(lo=0., hi=.25, estimate=.5), .25)
        self.assertEqual((x["covered"], x["direction"], x["interval_score"]), (1, 0, .25))
        y = api.score(dict(lo=.25, hi=.5, estimate=0), 0.)
        self.assertEqual((y["covered"], y["wrong"], y["interval_score"]), (0, 1, 5.25))
        self.assertEqual(api.score(dict(lo=-1., hi=-.1, estimate=1.), -.2)["correct"], 1)


if __name__ == "__main__":
    print(summary(), flush=True)
    unittest.main()
