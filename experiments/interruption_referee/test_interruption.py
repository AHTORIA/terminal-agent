"""R14P-3 interruption audit. Only pinned public code, registration and synthetic fixtures.

Run with Python 3.12 -I -B -S. No data, model, run directory or report argument.
"""
from __future__ import annotations

import ast
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest


EXP = Path(__file__).resolve().parents[1]
PIN = "301a60eaed5b28ca376ead892ec6645bfa2202c82a3c2bd6ec0b451c0736a655"
PROTOCOL = "27815a8536901adea997234b78f7eb03d6eac9f61e427375b70d7002453c222d"
OFFICIAL = ("prompt_memory1", "prompt_memory7", "gradient7",
            "metaprompt7", "metaprompt_one7", "metaprompt_two7")
SIMPLE = ("last", "log_last", "fewshot")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def registration():
    raw = (EXP / "procedure_suite/registered.json").read_bytes()
    require(sha256(raw).hexdigest() == PIN, "registration changed")
    protocol = (EXP.parent / "research/PRE_RELEASE_R14.md").read_bytes()
    require(sha256(protocol.replace(b"\r\n", b"\n")).hexdigest() == PROTOCOL,
            "protocol changed")
    return json.loads(raw)


def fixture_functions(plan):
    """Select only the pinned function bodies. No project imports or entry points."""
    ident = plan["allowed"][0]
    specs = (
        ("procedure/native.py", ident["harness"], {"digest", "write_once"}),
        ("procedure_replay/replay.py", ident["code"]["experiments/procedure_replay/replay.py"],
         {"frozen_call"}),
        ("procedure_suite/suite.py", plan["controls"]["procedure_suite/suite.py"],
         {"require", "jobs", "inventory", "preflight"}),
    )

    def blocked(*_):
        raise AssertionError("fixture reached feature access")

    scope = dict(json=json, sha256=sha256, Path=Path, SimpleNamespace=SimpleNamespace,
                 file_sha=lambda p: sha256(p.read_bytes()).hexdigest(), feature_only=blocked)
    for path, expected, selected in specs:
        text = (EXP / path).read_text(encoding="utf8")
        # Replay code is pinned as the hash of the serialized source string.
        value = scope["digest"](text) if path.endswith("/replay.py") else sha256(text.encode()).hexdigest()
        require(value == expected, "source changed " + path)
        nodes = [n for n in ast.parse(text).body
                 if isinstance(n, ast.FunctionDef) and n.name in selected]
        require({n.name for n in nodes} == selected, "missing function")
        exec(compile(ast.Module(body=nodes, type_ignores=[]), path, "exec"), scope)
    return SimpleNamespace(**{name: scope[name] for _, _, names in specs for name in names})


def dependencies(plan):
    """Structural coverage of primary inequalities only. No scores."""
    def arms(model, budget, *methods):
        return {(who, model, budget, arm) for who in plan["actors"] for arm in methods}

    return {
        "P1": arms("q4", "cap", "k_advice", *SIMPLE),
        "P2": arms("q4", "cap", "k_advice", *OFFICIAL),
        "P3": arms("q4", "cap", "k_advice", "k_scope0"),
        "P4": arms("q4", "cap", "k_advice", "k_commit")
              | arms("smp", "cap", "k_advice", "k_commit"),
        "P5": arms("smp", "cap", "k_advice", *SIMPLE, *OFFICIAL),
        "P6": arms("q4", "native", "gradient7", "signal_gradient7", "prompt_memory7",
                   "signal_prompt_memory7"),
    }


def p5_bounds(candidate, complete_max, prefixes, last_noninferior):
    """Integer margin envelope under only the 0..28 constraints on four unknown totals."""
    require(len(prefixes) == 4 and all(type(x) is int and 0 <= x <= 56 for x in prefixes),
            "four two-person prefix sums required")
    require(all(type(x) is int and 0 <= x <= 84 for x in (candidate, complete_max))
            and type(last_noninferior) is bool, "bad totals or per-person test")
    low = candidate - max(complete_max, max(prefixes) + 28)
    high = candidate - max(complete_max, max(prefixes))
    status = ("impossible" if not last_noninferior or high <= 0
              else "guaranteed" if low > 0 else "ambiguous")
    return low, high, status


class Cut(BaseException):
    """Bypass the ordinary exception handler in the synthetic transport only."""


class Meter:
    def reset(self):
        self.rows = []

    def logs(self):
        return dict(http=list(self.rows), elapsed_s=0)


class Interruption(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = registration()
        cls.fn = fixture_functions(cls.plan)

    def test_same_marker_at_distinct_simulated_costs(self):
        key = ["fixture", "optimizer", "old", "input"]
        seen = []
        for count in (0, 1, 2):
            with self.subTest(count=count), TemporaryDirectory() as tmp:
                path = Path(tmp) / "edits/042.json"
                meter = Meter()
                chat = (None, meter, SimpleNamespace(poll=lambda: None))

                def cut(_):
                    meter.rows.extend({"fixture": i} for i in range(count))
                    raise Cut()

                with self.assertRaises(Cut):
                    self.fn.frozen_call(path, key, cut, chat, "edit", 2)
                self.assertEqual(len(meter.rows), count)
                claim = path.with_suffix(".pending")
                self.assertEqual(list(path.parent.iterdir()), [claim])
                seen.append(claim.read_bytes())
                with self.assertRaisesRegex(RuntimeError, "Unresolved previous transport"):
                    self.fn.frozen_call(path, key, self.fail, chat, "edit", 2)
                self.assertEqual(claim.read_bytes(), seen[-1])
        self.assertEqual(seen, [self.fn.digest(key).encode()] * 3)
        self.assertEqual(len(seen[0]), 64)

    def test_ordinary_error_and_zero_allowance_have_receipts(self):
        for cap, reason, calls in ((0, "exhausted", 0), (1, "ValueError", 1)):
            with self.subTest(cap=cap), TemporaryDirectory() as tmp:
                path = Path(tmp) / "edits/042.json"
                meter = Meter()
                chat = (None, meter, SimpleNamespace(poll=lambda: None))

                def failure(_):
                    meter.rows.append({"fixture": 1})
                    raise ValueError("synthetic")

                row = self.fn.frozen_call(path, ["test"], failure, chat, "edit", cap)
                self.assertEqual((row["error"], len(row["http"])), (reason, calls))
                self.assertEqual(json.loads(path.read_bytes()), row)
                self.assertFalse(path.with_suffix(".pending").exists())

    def test_preflight_rejects_incomplete_fixtures_before_features(self):
        # An invented two-job study with a stub that fails on any feature request.
        plan = dict(actors=["fixture"], seeds=[1], models={"test": "toy"},
                    archives={"fixture": "unused"},
                    profiles=[dict(model="test", budget=b, arms=["a"]) for b in ("cap", "native")],
                    allowed=[dict(model="toy", cap=b, seed=1) for b in ("cap", "native")])
        cases = {"missing": "Missing or additional job", "arm": "Incomplete job",
                 **{s: "Unfinished or unaccounted file" for s in ("pending", "interrupted", "writing")}}
        for problem, message in cases.items():
            with self.subTest(problem=problem), TemporaryDirectory() as tmp:
                runs = Path(tmp)
                jobs = list(self.fn.jobs(plan))
                for i, job in enumerate(jobs):
                    if i and problem == "missing":
                        continue
                    folder = runs / job.key
                    self.fn.write_once(folder / "config.json", {})
                    if not i or problem != "arm":
                        self.fn.write_once(folder / "a/predictions.json", {})
                    if i and problem in ("pending", "interrupted", "writing"):
                        (folder / ("042." + problem)).write_bytes(b"a" * 64)
                with self.assertRaisesRegex(ValueError, message):
                    self.fn.preflight(plan, None, runs, "fixture")

    def test_structural_coverage_at_reported_cut(self):
        jobs = list(self.fn.jobs(self.plan))
        self.assertEqual(len(jobs), 12)
        self.assertEqual(jobs[10].key, "user_d--smp--cap--s1729")
        self.assertEqual(jobs[10].arms[31:], list(OFFICIAL[2:]))
        self.assertEqual(jobs[11].key, "user_d--smp--native--s1729")
        cells = [(j.actor, j.model, j.ident["cap"], a) for j in jobs for a in j.arms]
        cut = sum(len(j.arms) for j in jobs[:10]) + 31
        expected, prefix = set(cells), set(cells[:cut])
        self.assertEqual((len(cells), len(expected), len(prefix)), (282, 282, 266))
        self.assertEqual((len(expected) - len(prefix)) * 33 * len(self.plan["orders"]), 1056)
        deps = dependencies(self.plan)
        needed = set.union(*deps.values())
        self.assertTrue(needed <= expected)
        self.assertEqual((len(needed), len(needed & prefix)), (81, 77))
        self.assertEqual({p: len(d - prefix) for p, d in deps.items()},
                         dict(P1=0, P2=0, P3=0, P4=0, P5=4, P6=0))
        self.assertEqual(deps["P5"] - prefix,
                         {("user_d", "smp", "cap", a) for a in OFFICIAL[2:]})

    def test_p5_sharp_count_bounds_synthetic(self):
        # All 29**4 independent integer completions for this one synthetic prefix.
        sums = (3, 31, 29, 22)
        candidate, complete = 52, 44
        observed = {candidate - max(complete, *(a + b for a, b in zip(sums, extra)))
                    for extra in product(range(29), repeat=4)}
        lo, hi, status = p5_bounds(candidate, complete, sums, True)
        self.assertEqual((lo, hi, status), (-7, 8, "ambiguous"))
        self.assertEqual(observed, set(range(lo, hi + 1)))

    def test_p5_ties_and_per_person_requirement(self):
        sums = (30, 23, 21, 17)
        self.assertEqual(p5_bounds(59, 44, sums, True), (1, 15, "guaranteed"))
        self.assertEqual(p5_bounds(58, 44, sums, True), (0, 14, "ambiguous"))
        self.assertEqual(p5_bounds(44, 44, sums, True), (-14, 0, "impossible"))
        self.assertEqual(p5_bounds(59, 44, sums, False), (1, 15, "impossible"))
        with self.assertRaises(ValueError):
            p5_bounds(59, 44, sums[:3], True)


if __name__ == "__main__":
    unittest.main()
