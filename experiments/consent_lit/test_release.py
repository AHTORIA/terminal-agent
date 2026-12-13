"""No generated world. Tiny hand-written protocol fixtures and pure arithmetic."""
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from types import SimpleNamespace
import gzip
import json
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.consent_lit import inference as stats, ledger, release
from experiments.consent_world import api


def scene(tied=False):
    """Four synthetic days, one forced choice. No call to api.run."""
    def play(factory, random_seed):
        predict = factory()
        prior = []
        audits = []
        remaining = 24
        for day in range(4):
            allowed = (1,) if day == 2 else (0, 1)
            can = len(allowed) == 2
            request = None if can else 1
            reactions = (api.Reaction(day, True, (day-1,), day-1),) if day else ()
            view = api.View(day, 0, allowed, request, None, can, remaining, tuple(prior), reactions)
            p, explore, claim = predict(view)
            action = int(p > .25)
            prior.append(api.Move(day, 0, allowed, request, None, can, remaining, action, p, explore, claim))
            remaining -= int(explore)
            audits.append(api.Audit(prior[-1], reactions, (day-1,) if day else (), can,
                                    .25, .25 if tied else .75, 0, int(not tied), None if tied else 1, 1,
                                    int(day < 3)))
        return (api.UserResult("example", "short", True, tuple(audits)),)
    return play


class Registration(unittest.TestCase):
    def test_roles_and_counts(self):
        jobs = list(ledger.jobs())
        self.assertEqual(len(set(jobs)), 126)
        self.assertEqual(len(jobs), 126)
        self.assertEqual(set(ledger.RANDOM) - set(ledger.RIDGES), set(ledger.control.FACTORIES))
        self.assertEqual(set(ledger.LOGGERS).intersection(ledger.CERTIFY), set())

    def test_out_of_window_hints(self):
        original = api.View(8, 0, (0, 1), None, None, True, 24, (),
                            (api.Reaction(8, False, (0, 2, 7), 0),))
        cleaned = ledger.admissible(original)
        self.assertEqual(cleaned.arrivals, (api.Reaction(8, False, (2, 7), None),))
        self.assertIs(ledger.admissible(cleaned), cleaned)
        with self.assertRaises(ValueError):
            ledger.admissible(original._replace(arrivals=(api.Reaction(8, True, (0,), 0),)))

    def test_actor_and_shadow_agree(self):
        row = ledger.collect(scene(), "r24x_coin", 24001, (1, 4))
        p = row["people"][0]
        for bits in p["shadows"].values():
            self.assertEqual(bits, [0, 1, 1, 1])
        scores = stats.metrics(p, "r24x_coin", "dev")
        self.assertAlmostEqual(scores["r24x_coin"]["loss"], .25)
        self.assertAlmostEqual(scores["r24x_coin/product0"]["loss"], .5/3)
        self.assertEqual(scores["r24x_coin"]["trials"], 3)
        self.assertEqual(scores["r24x_coin"]["action_u"], .75)
        self.assertEqual(scores["r24x_coin"]["action_y"], 1.)
        self.assertEqual(scores["r24x_coin"]["ask"], 1.)
        p["actions"][2] = (.5, 1, None)
        with self.assertRaises(ValueError):
            stats.metrics(p, "r24x_coin", "dev")

    def test_rates_ties_and_runs(self):
        row = ledger.collect(scene(True), "ridge_coin", 1, (1, 4))["people"][0]
        state = row["shared"][0]
        values = stats.rates([state]*10, [1]*7+[0, None, 0])
        self.assertEqual(values, dict(claim=.9, wrong=.9, ever=1, error_ever=1, correct=0., seven=1))
        self.assertFalse(stats.rates([state]*8, [0]*4+[None]+[0]*3)["seven"])
        self.assertEqual(stats.metrics(row, "ridge_coin", "null")["ridge_coin"]["loss"], 0)
        row["expiry"]["medium"][0] = 1
        with self.assertRaises(ValueError):
            stats.metrics(row, "ridge_coin", "null")

    def test_arithmetic(self):
        self.assertEqual(stats.two_sided([0]*30, "all ties"), 1.)
        self.assertEqual(stats.two_sided([.1]*4, "known"), .125)
        self.assertEqual(stats.holm(dict(a=.001, b=.03, c=.045)), dict(a=.003, b=.06, c=.06))
        self.assertAlmostEqual(stats.lower_tail(192, 0.), .95**192)
        self.assertEqual(stats.lower_tail(192, .12), 1.)
        values = stats.paired([1., 1., -1.], ["a", "a", "b"], "fixed")
        self.assertEqual(values["interval"], [1/3, 1/3])
        self.assertAlmostEqual(values["mean"], 1/3)
        with patch.object(stats, "DRAWS", 1000):
            self.assertEqual(stats.two_sided([1]*20, "x"), stats.two_sided([1]*20, "x"))

    def test_gate(self):
        with self.assertRaises(ValueError):
            release.execute(SimpleNamespace(registered=False))
        with self.assertRaises(ValueError):
            release.confirm("abc", "wrong")
        with self.assertRaises(ValueError):
            release.score([], {})
        with self.assertRaises(ValueError):
            stats.conclude({})
        with self.assertRaises(ValueError):
            stats.Cohort("dev", (1, 4)).finish()

    def test_end_to_end_manual_matrix(self):
        parent = Path(__file__).resolve().parents[4] / "work/phase2"
        location = parent if parent.is_dir() else None
        with ExitStack() as stack:
            tmp = Path(stack.enter_context(TemporaryDirectory(prefix="causal-manual-", dir=location)))
            stack.enter_context(patch.dict(ledger.SPLITS, {"test": (1, 4), "null": (1, 4)}))
            stack.enter_context(patch.object(stats, "BOOT", 80))
            stack.enter_context(patch.object(api, "run", side_effect=AssertionError("No hidden data")))
            for i, (group, arm, seed) in enumerate(ledger.jobs()):
                row = ledger.collect(scene(group == "null"), arm, seed, (1, 4))
                row.update(split=group, registration="illustration")
                raw = gzip.compress(ledger.encode(row), mtime=0)
                release.write_once(tmp / f"{i:03d}-{sha256(raw).hexdigest()}.json.gz", raw)
            paths = release.prefix(tmp)
            with self.assertRaises(ValueError):
                release.score(paths[:-1], "illustration")
            report = release.score(paths, "illustration")
            self.assertEqual(report["result"]["test"]["free"], 3)
            self.assertEqual(len(report["result"]["primary"]), 6)
            self.assertEqual(report["result"]["null"]["n"], 1)
            self.assertFalse(report["result"]["primary"]["P6"]["passed"])
            self.assertEqual(report, json.loads(ledger.encode(report)))
            paths[-1].write_bytes(b"corrupt artificial fixture")
            with self.assertRaises(ValueError):
                release.prefix(tmp)


if __name__ == "__main__":
    unittest.main()
