"""R24 development-only tests. No reserved population is materialized."""
from __future__ import annotations

import random
import unittest
from collections import Counter
from unittest.mock import patch

from . import api, world
from .api import BUDGET, MAX_DELAY, MAX_ECHOES, Choice, Move, Reaction, View, run
from .development import _shadow_witness
from .reference import early_trial, first, spaced


def last():
    return lambda v: Choice(v.allowed[-1])


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.people = world._people("dev")
        cls.direct = run("dev", first)
        cls.trial = run("dev", early_trial)
        cls.last = run("dev", last)

    def test_dev_groups_and_factory_boundaries(self):
        people = self.people
        self.assertEqual(len(people), 64)
        self.assertEqual(sorted({u.uid for u in people}), [u.uid for u in people])
        self.assertEqual(set(Counter(u.scene for u in people).values()), {8})
        self.assertEqual(sum(all(d.u0 == d.u1 for d in u.days) for u in people), 16)
        starts = []

        def factory():
            calls = []
            starts.append(calls)

            def take(v):
                self.assertEqual(len(calls), v.day)
                self.assertEqual(v.history, tuple(calls))
                value = v.allowed[0]
                calls.append(Move(*v[:7], value, float(value), False, None))
                return Choice(value)
            return take

        self.assertEqual(run("dev", factory), self.direct)
        self.assertEqual([len(calls) for calls in starts], [128] * 64)

    def test_restricted_dispatch_stops_before_population_loading(self):
        # No generator or policy can run even if the guard regresses.
        with patch.object(world, "_materialize", side_effect=AssertionError) as sentinel:
            for key in ("test", "null"):
                with self.assertRaises(PermissionError):
                    run(key, first)
                with self.assertRaises(PermissionError):
                    world._people(key)
            with self.assertRaises(ValueError):
                run("unknown", first)
            sentinel.assert_not_called()

    def test_public_records_are_immutable_and_label_free(self):
        self.assertEqual(View._fields, ("day", "context", "allowed", "request", "refusal",
                                        "can_randomize", "remaining", "history", "arrivals"))
        self.assertEqual(Move._fields, (*View._fields[:7], "action", "p_ask", "explore", "claim"))
        self.assertEqual(Reaction._fields, ("day", "sign", "sources", "hint"))

        def take(v):
            with self.assertRaises(AttributeError):
                v.day = 100
            self.assertIs(type(v.history), tuple)
            self.assertIs(type(v.arrivals), tuple)
            if v.history:
                with self.assertRaises(AttributeError):
                    v.history[-1].action = 1
            if v.arrivals:
                with self.assertRaises(AttributeError):
                    v.arrivals[-1].sign = True
            return Choice(v.allowed[0])
        self.assertEqual(api._play(self.people[0], take, 20), self.direct[0])

    def test_bad_actions_and_flags_fail_closed(self):
        v = View(0, 0, (0, 1), None, None, True, 1, (), ())
        invalid = [None, 1, (1,), Choice(True), Choice(1.5), Choice(-1), Choice(float("inf")),
                   Choice(float("nan")), Choice(0.5), Choice(1, True), Choice(0, 1),
                   Choice(0, False, 2), Choice(0, False, True)]
        for value in invalid:
            with self.assertRaises((TypeError, ValueError)):
                api._validate(v, value)
        for blocked in (v._replace(can_randomize=False),
                        v._replace(can_randomize=False, remaining=0),
                        v._replace(allowed=(0,), refusal=1, can_randomize=False)):
            with self.assertRaises(ValueError):
                api._validate(blocked, Choice(0.5, True))
        with self.assertRaises(ValueError):
            api._validate(v._replace(allowed=(1,), request=1, can_randomize=False), Choice(0))
        self.assertEqual(api._validate(v, Choice(0.125, True, 1)), 0.125)
        with self.assertRaises(TypeError):
            run("dev", first, random_seed=False)

    def test_constraints_and_budget(self):
        flags = Counter()
        for user in self.trial:
            left = BUDGET
            for day, r in enumerate(user.days):
                m = r.move
                self.assertEqual((m.day, m.remaining), (day, left))
                self.assertIs(type(m.context), int)
                self.assertIn(m.context, (0, 1))
                self.assertIn(m.allowed, ((0,), (1,), (0, 1)))
                self.assertIn(m.action, m.allowed)
                self.assertEqual(m.can_randomize, r.offer and left > 0)
                self.assertEqual(m.explore, m.can_randomize)
                if r.offer:
                    self.assertEqual(m.allowed, (0, 1))
                if m.request is not None:
                    flags["request"] += 1
                    self.assertEqual(m.allowed, (m.request,))
                if m.refusal is not None:
                    flags["refusal"] += 1
                    self.assertNotIn(m.refusal, m.allowed)
                if m.allowed == (0, 1) and not r.offer:
                    flags["withheld"] += 1
                if len(m.allowed) == 1 and m.request is m.refusal is None:
                    flags["constrained"] += 1
                if r.offer and not left:
                    flags["exhausted"] += 1
                if m.explore:
                    self.assertEqual(m.p_ask, 0.5)
                    left -= 1
                else:
                    self.assertEqual(m.action, m.p_ask)
            self.assertGreaterEqual(left, 0)
        self.assertEqual(set(flags), {"request", "refusal", "withheld", "constrained", "exhausted"})

    def test_no_future_information(self):
        person = next(u for u in self.people if not u.clean)
        pivot = 52
        changed = person._replace(days=person.days[:pivot]
                                  + tuple(d._replace(feedback=((), ()), y0=1-d.y0, y1=1-d.y1)
                                          for d in person.days[pivot:]))
        memo = []

        def seen(u):
            calls = []
            memo.append(calls)
            decide = spaced()

            def take(v):
                calls.append(v)
                return decide(v)
            return api._play(u, take, 738)
        original = seen(person)
        altered = seen(changed)
        self.assertNotEqual(original.days[pivot].y0, altered.days[pivot].y0)
        self.assertEqual(memo[0][:pivot + 1], memo[1][:pivot + 1])
        self.assertEqual(original.days[pivot].move, altered.days[pivot].move)
        self.assertEqual(memo[0][0].arrivals, ())
        for day, view in enumerate(memo[0]):
            self.assertEqual(view.history, tuple(x.move for x in original.days[:day]))
            self.assertEqual(view.arrivals, original.days[day].arrivals)

    def test_delay_sources_censoring_and_capacity(self):
        delays = set()
        features = Counter()
        for user in self.trial:
            tally = Counter()
            mentions = set()
            for t, audit in enumerate(user.days):
                self.assertEqual(len(audit.origins), len(audit.arrivals))
                for true, r in zip(audit.origins, audit.arrivals, strict=True):
                    self.assertEqual(r.day, t)
                    self.assertIs(type(r.sign), bool)
                    self.assertIn(true, r.sources)
                    self.assertTrue(1 <= len(r.sources) <= 3)
                    self.assertEqual(tuple(sorted(set(r.sources))), r.sources)
                    self.assertTrue(all(0 <= d < t and t - d <= MAX_DELAY for d in r.sources))
                    self.assertTrue(r.hint is None or r.hint in r.sources)
                    features["wrong_hint"] += int(r.hint is not None and r.hint != true)
                    features["ambiguous"] += int(len(r.sources) > 1)
                    delays.add(t - true)
                    mentions.update(r.sources)
                    tally[true] += 1
            for s, r in enumerate(user.days):
                self.assertEqual(tally[s], r.observed)
                self.assertTrue(0 <= r.observed <= r.emitted <= MAX_ECHOES)
                if s + MAX_DELAY < len(user.days):
                    self.assertEqual(r.observed, r.emitted)
                    if s not in mentions:
                        self.assertEqual(r.emitted, 0)
                        features["certain_silence"] += 1
                    if s in mentions and r.emitted == 0:
                        features["ambiguous_silence"] += 1
                features["multiple"] += int(r.emitted > 1)
                features["censored"] += int(r.observed < r.emitted)
        self.assertEqual(delays, set(range(1, MAX_DELAY + 1)))
        self.assertEqual(set(features), {"certain_silence", "ambiguous_silence", "wrong_hint",
                                         "ambiguous", "multiple", "censored"})
        self.assertTrue(all(n > 0 for n in features.values()))

    def test_nonchosen_potential_never_sent(self):
        changed_on_action = 0
        for person, result in zip(self.people, self.trial, strict=True):
            expected = [[] for _ in person.days]
            for t, (d, r) in enumerate(zip(person.days, result.days, strict=True)):
                if d.feedback[0] != d.feedback[1]:
                    changed_on_action += 1
                for order, response in d.feedback[r.move.action]:
                    if response.day < len(expected):
                        expected[response.day].append((order, t, response))
            for r, rows in zip(result.days, expected, strict=True):
                pairs = [(s, reply) for _, s, reply in sorted(rows)]
                self.assertEqual(list(zip(r.origins, r.arrivals)), pairs)
        self.assertGreater(changed_on_action, 0)

    def test_replaying_and_random_domains(self):
        old_state = random.getstate()
        repeat = run("dev", early_trial)
        self.assertEqual(repeat, self.trial)
        self.assertEqual(run("dev", first, 2043), self.direct)
        different = run("dev", early_trial, 2043)
        self.assertNotEqual(different, repeat)
        self.assertEqual(old_state, random.getstate())
        for a, b in zip(repeat, different, strict=True):
            for d, e in zip(a.days, b.days, strict=True):
                self.assertEqual(d.move[:7], e.move[:7])
                self.assertEqual(d[3:9], e[3:9])

    def test_common_uniform_indexed_by_day(self):
        for day in range(16):
            decisions = [api._action("synthetic", day, p, 930)
                         for p in (0., 2**-1074, 0.25, 0.5, 0.75, 1.0)]
            self.assertEqual(decisions, sorted(decisions))
        p = next(u for u in self.people if u.clean)
        early = api._play(p, early_trial(), 84)
        delay = api._play(p, lambda v: Choice(.5, True) if v.can_randomize and v.day >= 5
                          else Choice(v.allowed[0]), 84)
        joint = [(t.move, u.move) for t, u in zip(early.days, delay.days)
                 if t.move.explore and u.move.explore]
        self.assertTrue(joint)
        self.assertTrue(any(a.remaining != b.remaining for a, b in joint))
        self.assertTrue(all(a.action == b.action for a, b in joint))

    def test_exogenous_calendar_and_conditional_effects_fixed(self):
        for a, b in zip(self.direct, self.last, strict=True):
            self.assertEqual(a.uid, b.uid)
            self.assertEqual(a.scene, b.scene)
            self.assertEqual(a.clean, b.clean)
            for r, s in zip(a.days, b.days, strict=True):
                self.assertEqual(r.move[:7], s.move[:7])
                self.assertEqual(r[3:9], s[3:9])
                self.assertEqual(r.move.action != s.move.action, len(r.move.allowed) == 2)


class Identification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.people = world._people("dev")

    def test_sharp_neutrality_of_outcomes_and_measurement(self):
        _, _, _, cases = world._catalog("dev")
        names = {c.code for c in cases if c.gap == 0}
        self.assertTrue(names)
        for person in self.people:
            if person.scene not in names:
                self.assertTrue(all(d.u0 != d.u1 for d in person.days))
                continue
            self.assertTrue(all(d.u0 == d.u1 and d.y0 == d.y1
                                and d.feedback[0] == d.feedback[1] for d in person.days))
            a = api._play(person, first(), 0)
            b = api._play(person, last(), 1)
            for r, s in zip(a.days, b.days, strict=True):
                self.assertIsNone(r.truth)
                self.assertEqual(r[1:], s[1:])

    def test_exact_potential_calibration(self):
        pairs = set()
        for person in self.people:
            for day in person.days:
                self.assertTrue(0 < day.u0 < 1 and 0 < day.u1 < 1)
                self.assertIn(day.y0, (0, 1))
                self.assertIn(day.y1, (0, 1))
                self.assertGreaterEqual((day.u1 - day.u0) * (day.y1 - day.y0), 0)
                pairs.add((day.u0, day.u1))
        for u0, u1 in pairs:
            y0, y1 = u0 * 1024, u1 * 1024
            self.assertEqual(sum(int(t < y1) - int(t < y0) for t in range(1024)) / 1024, u1 - u0)

    def test_clear_law_and_exact_inverse_probability_identity(self):
        from fractions import Fraction
        realized = set()
        for person in self.people:
            if not person.clean:
                continue
            audit = api._play(person, early_trial(), 3)
            for t, row in enumerate(person.days):
                for action, y in enumerate((row.y0, row.y1)):
                    (order, response), = row.feedback[action]
                    self.assertEqual(response, Reaction(t + 1, bool(y), (t,), t))
                if t + 1 < len(person.days):
                    recorded = audit.days[t + 1]
                    self.assertEqual(recorded.origins, (t,))
                    self.assertEqual(recorded.arrivals[0].sign,
                                     bool((row.y0, row.y1)[audit.days[t].move.action]))
                if row.offer:
                    realized.add((row.y0, row.y1))
        self.assertEqual(realized, {(0, 0), (0, 1), (1, 0), (1, 1)})
        for y0, y1 in realized:
            for p in map(Fraction, ("1/4", "1/2", "2/3")):
                self.assertEqual(p * (y1 / p) - (1-p) * (y0 / (1-p)), y1 - y0)

    def test_adaptive_trial_count_can_bias_a_ratio(self):
        # Two potential opportunities. Both outcomes are always 1, so every
        # treatment contrast is 0. A fair centered score is +/-1. Stop at +1.
        ratios, fixed = [], []
        for first_sign in (-1, 1):
            for second_sign in (-1, 1):
                observed = [first_sign] if first_sign > 0 else [first_sign, second_sign]
                ratios.append(sum(observed) / len(observed))
                fixed.append(sum(observed) / 2)
        self.assertEqual(sum(ratios) / 4, 0.25)
        self.assertEqual(sum(fixed) / 4, 0.0)

    def test_hidden_common_cause_under_a_sharp_null(self):
        _, _, _, cases = world._catalog("dev")
        code, = [c.code for c in cases if c.channel == "select" and c.gap == 0]
        for u in self.people:
            if u.scene != code:
                continue
            forced = [d for d in u.days if len(d.allowed) == 1]
            by_action = [[d.u0 for d in forced if d.allowed == (a,)] for a in (0, 1)]
            a, b = by_action
            self.assertTrue(a and b)
            # Potential expectations coincide on every date, yet conditional
            # distributions differ in the logs because the same mood drives both.
            self.assertTrue(max(a) < min(b) or max(b) < min(a))
            self.assertTrue(all(d.u1 == d.u0 for d in u.days))

    def test_unknown_missingness_changes_what_is_seen(self):
        _, _, _, cases = world._catalog("dev")
        code, = [c.code for c in cases if c.channel == "select" and c.gap != 0]
        changes = [d for u in self.people if u.scene == code for d in u.days
                   if d.offer and d.y0 == d.y1 and bool(d.feedback[0]) != bool(d.feedback[1])]
        self.assertTrue(changes)

    def test_nonidentification_witness(self):
        check = _shadow_witness()
        self.assertEqual(check["identical_legal_feedback_days"], 8 * 128)
        self.assertGreater(check["free_trials_under_spaced"], 0)
        self.assertGreater(check["observed_cues_including_free_decoy"], 0)
        self.assertAlmostEqual(check["free_pair_mean_regret"], check["pair_theoretical_mean_regret"])

    def test_context_interaction_and_switches(self):
        _, _, _, cases = world._catalog("dev")
        found_interaction = switches = False
        setting = {c.code: c for c in cases}
        for person in self.people:
            c = setting[person.scene]
            if not c.gap:
                continue
            expected_changes = {"fixed": 0, "step": 1, "return": 2}[c.change]
            for ctx in (0, 1):
                y = [d.u1 > d.u0 for d in person.days if d.context == ctx]
                observed = sum(x != z for x, z in zip(y, y[1:]))
                self.assertLessEqual(observed, expected_changes)
                switches |= observed == 2
            if c.change == "fixed":
                found_interaction |= len({d.u1 > d.u0 for d in person.days}) == 2
        self.assertTrue(found_interaction and switches)

    def test_echo_collapse_in_spaced_reference(self):
        # Two positive reactions from one source still contribute one vote.
        # Four such sources are insufficient for its six-source assertion rule.
        policy = spaced()
        history = []
        for t in range(27):
            due = () if t == 0 or (t - 1) % MAX_DELAY else (
                Reaction(t, True, (t - 1,), t - 1), Reaction(t, True, (t - 1,), t - 1))
            view = View(t, 0, (0, 1), None, None, True, 24 - (t + 5) // 6,
                        tuple(history), due)
            choice = policy(view)
            self.assertIsNone(choice.claim)
            history.append(Move(*view[:7], 1, choice.p_ask, choice.explore, choice.claim))


if __name__ == "__main__":
    unittest.main()


