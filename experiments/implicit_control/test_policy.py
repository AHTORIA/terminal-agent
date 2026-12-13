"""Offline R14P adapter checks. Synthetic inputs only, no dataset loaders or model calls."""
from itertools import product
from pathlib import Path
import random
import sys
import unittest

if __package__:
    from . import parity, policy
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from implicit_control import parity, policy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"procedure_replay"))
import interface as obs

KEY = ("personal", "verbosity")
TERNARY = ("professional", "tone_formality")


def read(setting, stance, key=KEY, scope="unspecified", reason="eligible", fact=""):
    return obs.Reading(*key, setting, stance, scope, reason, fact)


def expected(prefix, key, arm):
    """Independent per-key account using closed forms, no Q updater or feedback matrix."""
    choice = None
    logs = {k: [] for k in obs.SETTINGS[key[1]]}
    for r in prefix:
        if r.stance == "request":
            choice = r.setting
            for values in logs.values():
                values.clear()
            continue
        logs[r.setting].append(1 if r.stance == "accept" else -1)
        if arm == "ix_memrl_value":
            scores = {k: sum(.3*s*.7**j for j, s in enumerate(reversed(seq)))
                      for k, seq in logs.items()}
        else:
            scores = {k: sum(v)/len(v) if v else 0. for k, v in logs.items()}
        high = max(scores.values())
        selected = {k for k, v in scores.items() if abs(v-high) <= 1e-12 and v >= -1e-12}
        if len(selected) == 1:
            choice, = selected
        elif choice not in selected:
            choice = None
    return {} if choice is None else {key: choice}


class Competitor(unittest.TestCase):
    def test_pinned_source_and_tripwire(self):
        summary = parity.verify(policy)
        self.assertEqual(sum(v["updates"] for v in summary.values()), 7162)
        self.assertEqual(sum(v["paths"] for v in summary.values()), 1894)
        with self.assertRaises(ValueError):
            parity.check_files(Path(__file__))

    def test_full_reading_menu_and_guide(self):
        self.assertEqual(policy.SETTINGS, obs.SETTINGS)
        readings = [read(max(options, key=len), "request", (d, a), "standing")
                    for a, options in obs.SETTINGS.items() for d in obs.DOMAINS]
        self.assertEqual(len(readings), 42)
        self.assertEqual(len(policy.ARMS), 2)
        for arm in policy.ARMS:
            self.assertTrue(arm.startswith("ix_"))
            tbl = policy.typed(iter(readings), arm)
            self.assertEqual(len(tbl), 42)
            self.assertEqual(len(obs.guide(tbl)), 1930)
            self.assertLessEqual(len(obs.guide(tbl)), obs.MAX_GUIDE)
            self.assertIn(("any", "verbosity"), tbl)
            self.assertEqual(tbl, policy.requests_only(readings))
        with self.assertRaises(ValueError):
            policy.typed((), "unregistered")

    def test_real_observation_verification(self):
        # Only hand-authored text is used to test the project's verification boundary.
        session = obs.Session((dict(role="assistant", content="[action: verbosity=Terse]"),
                               dict(role="user", content="That was helpful.")))
        spec = dict(domain="personal", attribute="verbosity", setting="Terse",
                    stance="accept", scope="unspecified", quote="That was helpful.", fact="")
        row = obs.verify(session, spec)
        self.assertTrue(row.usable)
        skipped = [obs.verify(session, spec | changes) for changes in
                   ({"quote": "unverified"}, {"setting": "Detailed"},
                    {"scope": "temporary"}, {"stance": "unclear"})]
        skipped.append(obs.verify(session, None))
        self.assertFalse(any(r.usable for r in skipped))
        for arm in policy.ARMS:
            self.assertEqual(policy.typed(skipped, arm), {})
            self.assertEqual(policy.typed(skipped+[row], arm), {KEY: "Terse"})
            self.assertEqual(policy.typed([row]+skipped, arm), {KEY: "Terse"})

    def test_invalid_rows_rejected_without_payload(self):
        class Blocked:
            usable = False

            def __getattr__(self, name):
                raise AssertionError(f"Read field of excluded observation: {name}")

        for arm in policy.ARMS:
            self.assertEqual(policy.typed([Blocked(), read("Terse", "request", scope="temporary")], arm), {})
            for bad in [read("Terse", "unknown"), read("Formal", "accept"),
                        read("Terse", "accept", ("new", KEY[1])),
                        read("Terse", "accept", scope="unknown")]:
                with self.assertRaises(ValueError):
                    policy.typed([bad], arm)

    def test_reset_is_key_local_and_cannot_access_facts(self):
        other = read("Formal", "request", TERNARY)
        old = [read("Terse", "accept")]*12
        direct = read("Detailed", "request", scope="standing", fact=object())
        after = [read("Terse", "reject", fact=object()), read("Detailed", "accept")]
        for arm in policy.ARMS:
            self.assertEqual(policy.typed(old+[other, direct]+after, arm),
                             policy.typed([other, direct]+after, arm))
            self.assertEqual(policy.typed([direct], arm), {KEY: "Detailed"})
            self.assertEqual(policy.typed(old+[other], arm), {KEY: "Terse", TERNARY: "Formal"})
            self.assertEqual(policy.typed([], arm), {})
            # Deletion means replaying the remaining observations from an empty state.
            self.assertEqual(policy.typed(old+[direct], arm), {KEY: "Detailed"})
            self.assertEqual(policy.typed(old, arm), {KEY: "Terse"})

    def test_reject_and_ties(self):
        for arm in policy.ARMS:
            self.assertEqual(policy.typed([read("Terse", "reject")], arm), {KEY: "Detailed"})
            self.assertEqual(policy.typed([read("Formal", "reject", TERNARY)], arm), {})
            # The current setting can break a tie. The menu order cannot.
            for key in (KEY, TERNARY):
                options = policy.SETTINGS[key[1]]
                for ordered in (options, options[::-1]):
                    accepted = [read(x, "accept", key) for x in ordered]
                    self.assertEqual(policy.typed(accepted, arm), {key: ordered[0]})
                    refused = [read(x, "reject", key) for x in ordered]
                    self.assertEqual(policy.typed(refused, arm), {})

    def test_exhaustive_agreement_with_closed_forms(self):
        for key in (KEY, TERNARY):
            events = [read(x, stance, key) for x in obs.SETTINGS[key[1]]
                      for stance in ("request", "accept", "reject")]
            for n in range(5):
                for prefix in product(events, repeat=n):
                    for arm in policy.ARMS:
                        self.assertEqual(policy.typed(iter(prefix), arm), expected(prefix, key, arm))

    def test_ievo_row_normalization_and_prior(self):
        for weight in (.0001, .001, .01, .5):
            estimator = policy._Matrix(("a", "b", "c"), weight)
            self.assertEqual(estimator.distribution("a"), (.5, .5))
            for response in (False, True, True):
                ranked = estimator.observe("b", response)
            self.assertEqual(ranked[0][0], "b")
            self.assertAlmostEqual(ranked[0][1], weight/3, places=14)
            for option in "abc":
                self.assertAlmostEqual(sum(estimator.distribution(option)), 1.)
            self.assertEqual(estimator.distribution("c"), (.5, .5))

    def test_local_rng_and_repeatability(self):
        rng = random.getstate()
        seq = [read(k, "accept") for k in ("Terse", "Detailed", "Terse")]
        for arm in policy.ARMS:
            result = policy.typed(seq, arm)
            self.assertEqual(result, policy.typed(seq, arm))
        self.assertEqual(random.getstate(), rng)

    def test_same_counts_different_chronology(self):
        positive = [read("Terse", "accept")]
        negative = [read("Terse", "reject")]
        seq = positive*3 + negative*2
        self.assertEqual(policy.typed(seq, "ix_memrl_value"), {KEY: "Detailed"})
        self.assertEqual(policy.typed(seq[::-1], "ix_memrl_value"), {KEY: "Terse"})
        for values in (seq, seq[::-1]):
            self.assertEqual(policy.typed(values, "ix_ievo_matrix"), {KEY: "Terse"})

    def test_change_delay_and_noise(self):
        yes, no = [read("Terse", "accept")], [read("Terse", "reject")]
        trace = yes*20 + no*21
        delays = {arm: next(i for i in range(1, 22)
                            if policy.typed(trace[:20+i], arm)[KEY] == "Detailed")
                  for arm in policy.ARMS}
        self.assertEqual(delays, {"ix_memrl_value": 2, "ix_ievo_matrix": 21})
        brief = yes*20+no*2+yes
        self.assertEqual(policy.typed(brief, "ix_memrl_value"), {KEY: "Terse"})
        self.assertEqual(policy.typed(brief[:-1], "ix_memrl_value"), {KEY: "Detailed"})
        self.assertEqual(policy.typed(brief[:-1], "ix_ievo_matrix"), {KEY: "Terse"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
