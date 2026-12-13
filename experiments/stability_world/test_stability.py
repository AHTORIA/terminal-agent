"""Developer-only checks. The roster guard rejects every non-development draw."""

from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import random
import unittest
from unittest.mock import patch

if __package__:
    from . import development as dev, stream as s
else:
    import development as dev
    import stream as s


_DEV = ("dev", "dev-null")
_GUARD = None
_DATA = {}


def setUpModule():
    global _GUARD
    roster = s._roster

    def guarded(panel):
        if all(panel is not s._PANELS[name] for name in _DEV):
            raise AssertionError("non-development roster forbidden")
        return roster(panel)

    _GUARD = patch.object(s, "_roster", new=guarded)
    _GUARD.start()
    unittest.addModuleCleanup(_GUARD.stop)
    for split in _DEV:
        _DATA[split] = tuple(s.users(split))


class Integrity(unittest.TestCase):
    def test_static_config_only(self):
        # Counts, bounds and independent roots. No roster or RNG is requested here.
        declared = {
            "dev": (6, 8, 48), "dev-null": (4, 10, 48),
            "test": (8, 24, 80), "null": (6, 32, 80),
        }
        self.assertEqual(set(s._PANELS), set(declared))
        roots, codes = set(), set()
        for split, panel in s._PANELS.items():
            self.assertEqual((len(panel.cells), panel.per_cell, panel.horizon), declared[split])
            self.assertNotIn(panel.root, roots)
            self.assertEqual(len(bytes.fromhex(panel.root)), 24)
            roots.add(panel.root)
            for cell in panel.cells:
                self.assertNotIn(cell.code, codes)
                codes.add(cell.code)
                _, story, r, v, rec = cell
                self.assertIn(story.kind, {"fixed", "none", "single", "both", "glide", "renew"})
                self.assertEqual(story.kind == "none", split.endswith("null"))
                self.assertTrue(0 <= story.lo <= story.hi < panel.horizon)
                self.assertEqual(story.width > 0, story.kind == "glide")
                self.assertEqual(story.hazard > 0, story.kind == "renew")
                self.assertTrue(0 <= r.silence[0] <= r.silence[1] <= panel.horizon)
                for p in (*r[:-1], *v, *rec, story.same, story.hazard,
                          r.habit - r.swing, r.habit + r.swing,
                          v.direction + v.tone + v.order, v.repeat + v.extra):
                    self.assertTrue(0. <= p <= 1., (cell.code, p))
                if story.kind == "none":
                    self.assertEqual(v.direction, 0.)

    def test_reject_unknown_and_non_development(self):
        with self.assertRaises(ValueError):
            next(s.users("unknown"))
        with patch.object(s, "users", side_effect=AssertionError("generator reached")):
            for name in ("test", "null", "demo"):
                with self.assertRaisesRegex(ValueError, "development only"):
                    dev.evaluate(name)

    def test_all_rows_and_types(self):
        ids, profiles, contexts, actions, signs = set(), set(), set(), set(), set()
        flags = Counter()
        for split, rows in _DATA.items():
            panel = s._PANELS[split]
            self.assertEqual([uid for uid, _, _ in rows], sorted(uid for uid, _, _ in rows))
            self.assertEqual(Counter(code for _, code, _ in rows),
                             Counter({c.code: panel.per_cell for c in panel.cells}))
            for uid, code, days in rows:
                self.assertIs(type(code), str)
                self.assertIs(type(uid), str)
                self.assertRegex(uid, r"^u[0-9a-f]{24}$")
                self.assertNotIn(uid, ids)
                ids.add(uid)
                log = tuple((m, q) for m, q, _ in days)
                self.assertNotIn(log, profiles)
                profiles.add(log)
                self.assertIs(type(days), tuple)
                self.assertEqual(len(days), panel.horizon)
                for daily in days:
                    self.assertIs(type(daily), tuple)
                    moves, cues, truth = daily
                    for field in daily:
                        self.assertIs(type(field), tuple)
                    self.assertEqual(len(truth), 2)
                    if split.endswith("null"):
                        self.assertEqual(truth, (None, None))
                    else:
                        self.assertTrue(all(type(t) is int and t in (0, 1) for t in truth))
                    self.assertLessEqual(len(moves), 5)
                    self.assertLessEqual(len(cues), 8)
                    flags.update(empty=int(not moves), silent=int(bool(moves) and not cues),
                                 full=int(len(cues) == 8))
                    for move in moves:
                        self.assertIs(type(move), tuple)
                        c, a = move
                        self.assertIs(type(c), int)
                        self.assertIs(type(a), int)
                        contexts.add(c)
                        actions.add(a)
                    for cue in cues:
                        self.assertIs(type(cue), tuple)
                        sign, src, hint = cue
                        self.assertIs(type(sign), bool)
                        signs.add(sign)
                        self.assertIs(type(src), tuple)
                        self.assertGreater(len(src), 0)
                        self.assertEqual(tuple(sorted(set(src))), src)
                        self.assertTrue(all(type(i) is int and 0 <= i < len(moves) for i in src))
                        if hint is not None:
                            self.assertIs(type(hint), int)
                            self.assertIn(hint, src)
                        flags.update(hint=int(hint is not None), broad=int(len(src) > 1))
        self.assertEqual(len(ids), 88)
        self.assertEqual(contexts, {0, 1})
        self.assertEqual(actions, {0, 1})
        self.assertEqual(signs, {False, True})
        self.assertTrue(all(value > 0 for value in flags.values()))

    def test_domain_separation_and_no_global_rng(self):
        seen = set()

        def unique(key):
            self.assertNotIn(key, seen)
            seen.add(key)

        initial = random.getstate()
        for split, rows in _DATA.items():
            panel = s._PANELS[split]
            for _, _, subject in s._roster(panel):
                unique(subject)
                for branch in ("id", "truth", "traits", "mood"):
                    unique(s._key(subject, branch))
                for day in range(panel.horizon):
                    day_key = s._key(subject, "day", day)
                    unique(day_key)
                    for channel in s._CHANNELS:
                        unique(s._key(day_key, channel))
            self.assertEqual(rows, tuple(s.users(split)))
        self.assertEqual(initial, random.getstate())
        self.assertNotEqual(s._key(b"toy", 1), s._key(b"toy", "1"))
        self.assertNotEqual(s._key(b"toy", "ab", "c"), s._key(b"toy", "a", "bc"))


class Chronology(unittest.TestCase):
    def test_day_prefix_does_not_depend_on_horizon(self):
        for split, rows in _DATA.items():
            for (uid, cell, key), (who, code, days) in zip(s._roster(s._PANELS[split]), rows, strict=True):
                self.assertEqual((uid, cell.code), (who, code))
                for n in (0, 1, 17, 47):
                    self.assertEqual(tuple(s._days(cell, key, n)), days[:n])

    def test_action_observes_only_delivered_cues_on_all_dev_days(self):
        original_action = s._action
        original_day = s._conversation
        counts = Counter()

        def checked_day(*args):
            history, arrivals = [], []

            def checked_action(context, moves, cues, person, routine, rng):
                history.append((tuple(moves), tuple(cues)))
                return original_action(context, moves, cues, person, routine, rng)

            with patch.object(s, "_action", new=checked_action):
                out = original_day(*args, trace=arrivals)
            moves, cues, _ = out
            self.assertEqual(tuple(x[2] for x in arrivals), cues)
            self.assertEqual(len(history), len(moves))
            self.assertEqual([x[0] for x in arrivals], sorted(x[0] for x in arrivals))
            seen_originals = set()
            for parcel, n_seen, cue in arrivals:
                self.assertIn(parcel.origin, cue[1])
                self.assertGreaterEqual(parcel.due, parcel.origin)
                self.assertEqual(n_seen, min(parcel.due + 1, len(moves)))
                self.assertLess(max(cue[1]), n_seen)
                if parcel.copy:
                    self.assertIn(parcel.origin, seen_originals)
                else:
                    seen_originals.add(parcel.origin)
                counts.update(delayed=int(parcel.due > parcel.origin), echo=int(bool(parcel.copy)))
            for i, (prior_moves, prior_cues) in enumerate(history):
                self.assertEqual(prior_moves, moves[:i])
                self.assertEqual(prior_cues, tuple(q for _, n, q in arrivals if n <= i))
                counts.update(actions=1, with_cues=int(bool(prior_cues)))
            return out

        with patch.object(s, "_conversation", new=checked_day):
            for split, rows in _DATA.items():
                self.assertEqual(tuple(s.users(split)), rows)
        self.assertGreater(counts["delayed"], 0)
        self.assertGreater(counts["echo"], 0)
        self.assertTrue(0 < counts["with_cues"] < counts["actions"])

    def test_reaction_uses_visible_hint_not_hidden_origin(self):
        p = s._Person(1, (0, 0), 0, False)
        r = s._Routine(0., 1., .5, 0., 0., 0., 1.)
        moves = [(0, 0), (0, 1)]
        for positive, hint, desired in [(True, 0, 0), (False, 0, 1), (True, None, 1), (False, None, 0)]:
            cues = [(positive, (0, 1), hint)]
            self.assertEqual(s._action(0, moves, cues, p, r, random.Random(1)), desired)
            self.assertEqual(s._action(1, moves, cues, p, r, random.Random(1)), 1)

    def test_toy_truth_transitions_and_strength(self):
        # Isolated three- to five-step state transitions, no panel or dialogue.
        def sequence(story):
            return list(s._preferences(story, b"toy-trajectory", 5))

        jump = sequence(s._Story("both", 1., 2, 2))
        self.assertEqual(jump[0], jump[1])
        self.assertEqual(jump[2][0], tuple(1 - x for x in jump[1][0]))
        self.assertEqual(jump[2], jump[4])
        glide = sequence(s._Story("glide", 1., 2, 2, 2))
        self.assertEqual([w[0] for _, w in glide], [.75, .25, .25, .75, 1.])
        self.assertEqual([t for t, _ in glide], [t for t, _ in jump])
        changes = sequence(s._Story("renew", .5, hazard=1.))
        for (a, _), (b, _) in zip(changes, changes[1:]):
            self.assertEqual(b, tuple(1 - x for x in a))

    def test_identifiable_and_unidentifiable_controls(self):
        clear = s._PANELS["dev"].cells[0]
        for c in (0, 1):
            for y in (0, 1):
                match = s._positive(clear.voice, False, 4, (c, y), (y, y), (1., 1.))
                mismatch = s._positive(clear.voice, True, 0, (c, 1-y), (y, y), (1., 1.))
                self.assertAlmostEqual(match, .79)
                self.assertAlmostEqual(mismatch, .21)
        present = s._PANELS["dev"].cells[-1]
        absent = s._PANELS["dev-null"].cells[-1]
        self.assertEqual(present[2:], absent[2:])
        self.assertEqual(present.voice.direction, 0.)
        for i in range(8):
            key = s._key(b"paired-dev-only", i)
            a = tuple(s._days(present, key, 48))
            b = tuple(s._days(absent, key, 48))
            self.assertTrue(all(x[2] != y[2] for x, y in zip(a, b, strict=True)))
            self.assertEqual([d[:2] for d in a], [d[:2] for d in b])


class DevelopmentBaseline(unittest.TestCase):
    def test_ties_wrong_hints_negative_votes_and_silent_expiration(self):
        model = dev.Tally(7)
        self.assertEqual(model.predict(), ((0, False), (0, False)))
        moves = ((0, 0), (1, 1))
        model.observe(moves, ((False, (0, 1), 1),) * 8)
        for _ in range(7):
            self.assertEqual(model.predict(), ((1, True), (0, True)))
            model.observe((), ())
        self.assertEqual(model.predict(), ((0, False), (0, False)))
        model.observe(moves, ((True, (1,), None), (False, (1,), None)))
        self.assertEqual(model.predict()[1], (0, False))

    def test_no_same_day_or_label_information(self):
        days = _DATA["dev"][0][2]
        for width in (None, 7):
            reference = dev.forecasts(days, width)
            self.assertEqual(reference[0], ((0, False), (0, False)))
            masked = tuple((m, q, (None, None)) for m, q, _ in days)
            self.assertEqual(reference, dev.forecasts(masked, width))
            for t in (0, 13, 30, 47):
                future = days[:t] + (((), (), (None, None)),) * (len(days) - t)
                self.assertEqual(reference[:t+1], dev.forecasts(future, width)[:t+1])

    def test_manual_retention_switch_and_false_alarm_denominators(self):
        days = tuple(((), (), (int(t >= 15), 0)) for t in range(31))
        pred = (((0, False), (0, False)),) * 31
        score = dev.measures(days, pred)
        self.assertAlmostEqual(score["accuracy"], 46/62)
        self.assertAlmostEqual(score["both_endpoints_correct_14"], 18/20)
        self.assertEqual(score["first7_after_change"], 0.)
        absent = (((), (), (None, None)),) * 7
        fixed = (((1, True), (0, False)),) * 7
        score = dev.measures(absent, fixed)
        self.assertNotIn("accuracy", score)
        self.assertEqual(score["assertion_fraction"], .5)
        self.assertEqual(score["ever_same_direction_firm_7"], 1)
        flip = (((0, True), (0, False)),) + fixed[1:]
        self.assertEqual(dev.measures(absent, flip)["ever_same_direction_firm_7"], 0)

    def test_independent_fractional_reference(self):
        for split in _DEV:
            seen = set()
            for _, code, days in _DATA[split]:
                if code in seen:
                    continue
                seen.add(code)
                for width in (None, 7):
                    outputs = dev.forecasts(days, width)
                    for t, pair in enumerate(outputs):
                        n = max(0, t - width) if width else 0
                        mass = [[Fraction(), Fraction()] for _ in range(2)]
                        for moves, cues, _ in days[n:t]:
                            for sign, src, _ in cues:
                                for i in src:
                                    c, a = moves[i]
                                    mass[c][a ^ (not sign)] += Fraction(1, len(src))
                        for c, (zero, one) in enumerate(mass):
                            p = (one + 1) / (one + zero + 2)
                            self.assertEqual(pair[c], (
                                int(p > Fraction(1, 2)),
                                one + zero >= 4 and not Fraction(1, 4) < p < Fraction(3, 4),
                            ))

    def test_saved_development_summary_and_frozen_inputs(self):
        base = Path(__file__).resolve().parent
        expected = {
            "stream.py": "4c1290e4e2f4ff57333f43283ef246a43810a019d0794acc8e6f2666d56984ad",
            "development.py": "daab08b1b1d3b64da3958a4ec8a8225a5089f20d91e7e5bcc1d3bd60833cb560",
            "development-summary.json": "266ed0f47e011129166b9e9933744f6873087fdec2ce764224cebf3844c08dfd",
        }
        for filename, digest in expected.items():
            self.assertEqual(sha256((base / filename).read_bytes()).hexdigest(), digest)
        self.assertEqual(dev.report(), json.loads((base / "development-summary.json").read_bytes()))


if __name__ == "__main__":
    unittest.main()
