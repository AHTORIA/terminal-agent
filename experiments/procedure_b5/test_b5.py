"""Run directly with Python 3.10+ and -I -B. Reads only the two pinned files."""

from __future__ import annotations

import hashlib
import random
import sys
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(ROOT.parent))
    __package__ = ROOT.name

from . import CusumGate, DerivativeGate, IntegralGate, Procedure, stress
from .upstream.gates import DerivativeGate as AuthorD
from .upstream.gates import IntegralGate as AuthorI


def trace(gate, errors):
    return [gate.observe("a", e == 0).reason for e in errors]


def author_trace(gate, errors, budget=180):
    """Public Scheduler gate order, assuming every invocation changes the prompt."""
    calls = 0
    actions = []
    for t, error in enumerate(errors):
        gate.observe(float(error))
        if gate.should_rollback():
            actions.append((t, "rollback"))
            gate.on_rollback()
        elif calls < budget and gate.should_fire():
            calls += 1
            actions.append((t, "edit"))
            gate.on_edit()
    return actions


def algorithm_one(errors, *, budget, alpha, tau_i, window, tau_d, derivative):
    """Literal Appendix A reference, intentionally separate state and full prefix."""
    history, post = [], []
    pre = None
    cooldown = calls = 0
    evidence = False
    a = 0.0
    for e in errors:
        if e is None:
            yield "missing", calls
            continue
        restored = False
        if pre is not None:
            post.append(e)
            if len(post) == window:
                if sum(post) / window >= sum(pre) / window + tau_d:
                    restored, evidence, a = True, False, 0.0
                pre = None
        history.append(e)
        if not restored:
            a = alpha * a + e
            evidence = evidence or e >= 1
        if cooldown > 0:
            cooldown -= 1
            yield "rollback" if restored else "cooldown", calls
        elif evidence and a >= tau_i:
            if calls >= budget:
                yield "budget", calls
                continue
            if derivative:
                if len(history) >= window:
                    pre, post = history[-window:], []
                cooldown = window
            calls += 1
            a, evidence = 0.0, False
            yield "edit", calls
        else:
            yield "wait", calls


class Conformance(unittest.TestCase):
    def test_pinned_files(self):
        expected = {
            "gates.py": "498f32dbcc2369a8ddfb193766588b8b69eafce402931568ad36462421008e20",
            "LICENSE": "f234b4c110f87b0bf0e53244be38fe64e0ddca6e7c84bb6d2b2bf7842ff3a4de",
        }
        for file, checksum in expected.items():
            data = (ROOT / "upstream" / file).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), checksum)

    def test_fixed_sequences_and_decay_boundary(self):
        for seq, expected in [
            ([1, 0, 1], [(2, "edit")]),
            ([1] + [0] * 5 + [1], [(6, "edit")]),
            ([1] + [0] * 6 + [1], []),
            ([0] * 20, []),
            ([1] * 6, [(1, "edit"), (3, "edit"), (5, "edit")]),
        ]:
            self.assertEqual(author_trace(AuthorI(), seq), expected)
            self.assertEqual([(i, v) for i, v in enumerate(trace(IntegralGate(), seq))
                              if v == "edit"], expected)
        self.assertEqual(trace(IntegralGate(alpha=.5), [1, 1]), ["wait", "edit"])
        self.assertEqual(trace(IntegralGate(tau_i=0), [0, 1]), ["wait", "edit"])

    def test_randomized_against_author_and_algorithm(self):
        rng = random.Random(261016129)
        for trial in range(256):
            shared = dict(budget=rng.choice((0, 1, 3, 8, 180)),
                          alpha=rng.choice((0.0, .5, .9, 1.0)),
                          tau_i=rng.choice((0, 1, 1.5, 1.99, 3.1)))
            guard = dict(window=rng.choice((1, 2, 5, 9)),
                         tau_d=rng.choice((0., .15, .5, 1.)))
            k = rng.choice((1, 3, 8, 15))
            errors = rng.choices([0, 1, None], weights=[5, 4, 1], k=120)
            raw = AuthorI(alpha=shared["alpha"], tau_i=shared["tau_i"])
            raw_calls = 0
            for d in (False, True):
                gate = (DerivativeGate(history_size=k, **shared, **guard) if d
                        else IntegralGate(history_size=k, **shared))
                ref = algorithm_one(errors, **shared, **guard, derivative=d)
                prefix = []
                for t, e in enumerate(errors):
                    if e is not None:
                        prefix.append(str(t))
                    got = gate.observe(str(t), None if e is None else e == 0)
                    self.assertEqual((got.reason, got.calls), next(ref), (d, trial, t))
                    self.assertEqual(got.observations, len(prefix))
                    self.assertEqual([h.action for h in got.history], prefix[-k:])
                    if not d and e is not None:
                        raw.observe(float(e))
                        fire = raw_calls < shared["budget"] and raw.should_fire()
                        if fire:
                            raw.on_edit()
                            raw_calls += 1
                        self.assertEqual((got.fire, got.calls), (fire, raw_calls))

    def test_published_d_never_rearms_after_a_good_window(self):
        # Zero-based t=4 is the first edit. Every subsequent cumulative
        # post mean is below 0.55, even for an arbitrarily long repetition.
        errors = [0, 0, 0, 1, 1] + [0] * 5 + [1, 1, 0, 0, 0] * 24
        self.assertEqual(author_trace(AuthorD(), errors), [(4, "edit")])
        paper = trace(DerivativeGate(), errors)
        self.assertEqual([i for i, a in enumerate(paper) if a == "edit"][:2], [4, 11])

    def test_published_d_can_rollback_too_late(self):
        errors = [0, 0, 0, 1, 1] + [0] * 5 + [1] * 7
        self.assertEqual(author_trace(AuthorD(), errors, budget=1),
                         [(4, "edit"), (16, "rollback")])
        self.assertNotIn("rollback", trace(DerivativeGate(budget=1), errors))

    def test_paper_d_keeps_evidence_while_paused(self):
        errors = [1] * 7 + [0]
        self.assertEqual(author_trace(AuthorD(), errors), [(1, "edit")])
        self.assertEqual(trace(DerivativeGate(), errors),
                         ["wait", "edit"] + ["cooldown"] * 5 + ["edit"])


class Contracts(unittest.TestCase):
    def test_budget_noop_and_invalid(self):
        calls = []
        replies = iter([None, " ", "old", "new"])

        def editor(old, h):
            calls.append(old)
            return next(replies)

        runner = Procedure("old", IntegralGate(budget=4), editor)
        self.assertEqual(trace(runner, [1] * 10), ["wait", "edit"] * 4 + ["wait", "budget"])
        self.assertEqual(calls, ["old"] * 4)
        self.assertEqual((runner.gate.calls, runner.instruction), (4, "new"))
        self.assertEqual(trace(IntegralGate(budget=0), [1, 1]), ["wait", "budget"])

    def test_optional_driver_does_not_swallow_errors(self):
        def broken(old, h):
            raise RuntimeError("test failure")

        proc = Procedure("old", IntegralGate(tau_i=1), broken)
        with self.assertRaisesRegex(RuntimeError, "test failure"):
            proc.observe("a", False)
        self.assertEqual((proc.instruction, proc.gate.calls), ("old", 1))

    def test_history_is_visible_ordered_and_immutable(self):
        gate = IntegralGate(history_size=3)
        first = gate.observe("a", False, "c", "f")
        missing = gate.observe("b", None, "other", "no observation")
        self.assertEqual((first.history, 1), (missing.history, missing.observations))
        self.assertEqual(missing.reason, "missing")
        gate.observe("c", True)
        fire = gate.observe("d", False)
        self.assertTrue(fire.fire)
        self.assertEqual([(h.action, h.accepted, h.context, h.feedback) for h in fire.history],
                         [("a", False, "c", "f"), ("c", True, "", ""), ("d", False, "", "")])
        gate.observe("e", True)
        self.assertEqual([h.action for h in gate.history], ["c", "d", "e"])
        self.assertEqual(len(first.history), 1)
        with self.assertRaises(FrozenInstanceError):
            first.history[0].accepted = True

    def test_rollback_after_last_allowed_call_and_missing(self):
        proc = Procedure("old", DerivativeGate(budget=1), lambda old, h: "new")
        trace(proc, [0, 0, 0, 1, 1] + [1] * 4)
        self.assertEqual(proc.observe("x", None).reason, "missing")
        self.assertEqual(proc.instruction, "new")
        d = proc.observe("x", False)
        self.assertTrue(d.rollback)
        self.assertFalse(d.fire)
        self.assertEqual((d.calls, proc.instruction, d.observations), (1, "old", 10))
        self.assertEqual(trace(proc, [1, 1]), ["wait", "budget"])

    def test_failed_attempt_never_restores_an_older_snapshot(self):
        replies = iter(["first", None])
        proc = Procedure("original", DerivativeGate(window=3), lambda old, h: next(replies))
        got = trace(proc, [0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1])
        self.assertEqual(got[-1], "rollback")
        self.assertEqual((proc.instruction, proc.gate.calls), ("first", 2))

    def test_reject_wrong_types_before_consuming(self):
        for args in [dict(budget=True), dict(history_size=0), dict(alpha=-1),
                     dict(alpha=1.1), dict(tau_i=float("nan")), dict(window=0),
                     dict(tau_d=float("inf")), dict(tau_i=-1)]:
            with self.assertRaises(ValueError):
                DerivativeGate(**args)
        gate = IntegralGate()
        for args in [("", True), ("x", 1), ("x", .9), ("x", "False"), ("a", True, None)]:
            with self.assertRaises(ValueError):
                gate.observe(*args)
        self.assertEqual((gate.observations, gate.calls, gate.history), (0, 0, ()))

    def test_isolation_between_streams(self):
        left, right = IntegralGate(), IntegralGate()
        self.assertFalse(left.observe("x", False).fire)
        self.assertFalse(right.observe("x", False).fire)
        self.assertTrue(left.observe("x", False).fire)
        self.assertEqual(right.calls, 0)


class StressTests(unittest.TestCase):
    def test_cusum_matches_simple_control(self):
        for args in [dict(p0=0), dict(p1=1), dict(p0=.6, p1=.5), dict(threshold=0)]:
            with self.assertRaises(ValueError):
                CusumGate(**args)
        for case in stress.SCENARIOS:
            for seed in range(12):
                for cap in (8, 180):
                    edit = stress.editor(.7)
                    a = Procedure("short", CusumGate(budget=cap), edit)
                    b = stress.Control("cusum", cap, edit)
                    for _, sensor, logged in stress.stream(case, seed):
                        action = logged if case.logged else a.instruction
                        accepted = None if sensor is None else action == sensor
                        self.assertEqual(a.observe(action, accepted).fire,
                                         b.observe(action, accepted) == "edit")
                        self.assertEqual((a.instruction, a.gate.calls), (b.instruction, b.calls))

    def test_score_before_feedback_and_no_clean_label_access(self):
        seq = [("long", "long", "short")] * 5
        self.assertEqual(stress.run(seq, "integral", 8, .7), stress.Outcome(3, 1, 1, 0))
        for logged in (False, True):
            events = list(stress.stream(stress.Scenario("toy"), 0))
            inverted = [(stress.OTHER[t], s, h) for t, s, h in events]
            for m in stress.METHODS:
                a = stress.run(events, m, 8, .7, logged=logged)
                b = stress.run(inverted, m, 8, .7, logged=logged)
                self.assertEqual(a.correct + b.correct, len(events))
                self.assertEqual((a.attempts, a.changes, a.restores),
                                 (b.attempts, b.changes, b.restores))

    def test_logged_rejections_do_not_follow_current_policy(self):
        # Repeated rejected historical actions can consume every permitted
        # attempt even after the current instruction has become correct.
        seq = [("long", "long", "short")] * 20
        self.assertEqual(stress.run(seq, "integral", 8, .7, logged=True),
                         stress.Outcome(18, 8, 1, 0))
        self.assertEqual(stress.run(seq, "integral", 8, .7),
                         stress.Outcome(18, 1, 1, 0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
