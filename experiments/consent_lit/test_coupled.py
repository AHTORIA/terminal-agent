"""Independent small-state check: enumerate source assignments, direct HMM."""
from itertools import product
from math import fsum, log, prod
from pathlib import Path
from random import Random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.consent_lit.coupled import Filter, Model, Policy, information
from experiments.consent_world.api import Choice, Move, Reaction, View


STATES = tuple(product((-1, 1), repeat=3))


def views(actions, observations, contexts=None):
    past = []
    for i in range(len(actions) + 1):
        c = (i % 2 if contexts is None else contexts[i])
        arrivals = tuple(Reaction(i, sign, tuple(refs), hint)
                         for sign, refs, hint in observations.get(i, ()))
        yield View(i, c, (0, 1), None, None, True, 24, tuple(past), arrivals)
        if i < len(actions):
            a = actions[i]
            past.append(Move(i, c, (0, 1), None, None, True, 24, a, a, False, None))


def enumerate_paths(history, arrivals, spec, delay):
    options = []
    for r in arrivals:
        candidates = [s for s in r.sources if 1 <= r.day - s <= delay]
        n = len(candidates)
        def mass(s):
            if n == 1 or r.hint not in candidates:
                return 1 / n
            return spec.hint if r.hint == s else (1 - spec.hint) / (n - 1)
        options.append([(s, mass(s), int(r.sign) * 2 - 1) for s in candidates])
    for path in product(*options):
        counts = [[] for _ in history]
        for s, _, value in path:
            counts[s].append(value)
        if all(len(x) <= 3 for x in counts):
            yield prod(x[1] for x in path), [sum(x) / len(x) if x else 0. for x in counts]


def oracle(history, arrivals, model, delay):
    weighted = list(enumerate_paths(history, arrivals, model, delay))
    if model.method == "product":
        z = sum(w for w, _ in weighted)
        q = [sum(w * v[i] for w, v in weighted) / z for i in range(len(history))]
        weighted = [(1., q)]
    h = model.hazard / 2
    trans = [[(s[0] == t[0]) * prod(1 - h if s[k] == t[k] else h for k in (1, 2))
              for t in STATES] for s in STATES]
    total = [0.] * 8
    for weight, qs in weighted:
        state = [weight / 8] * 8
        for action, q in zip(history, qs, strict=True):
            for j, s in enumerate(STATES):
                state[j] *= 1 + q * (model.beta * s[0] + model.gamma * (2 * action.action - 1)
                                     * s[action.context + 1])
            state = [fsum(f * g for f, g in zip(state, row)) for row in zip(*trans)]
        total = [x + y for x, y in zip(total, state)]
    probs = [x / fsum(total) for x in total]
    moments = [fsum(p * prod(s[k] for k in range(3) if i & (1 << k))
                    for p, s in zip(probs, STATES)) for i in range(8)]
    return moments, probs


def mutual(probs, model, context):
    answers = []
    for a in (-1, 1):
        joint = {(d, y): 0. for d, y in product((-1, 1), repeat=2)}
        for p, s in zip(probs, STATES):
            d = s[1 + context]
            for y in (-1, 1):
                joint[d, y] += p * (1 + y * (model.beta * s[0] + model.gamma * d * a)) / 2
        answers.append(sum(p * log(p / (p + joint[d, -y]) / (p + joint[-d, y]))
                           for (d, y), p in joint.items() if p > 0))
    return answers


class TestCoupled(unittest.TestCase):
    def agree(self, got, oracle_result):
        for a, b in zip(got, oracle_result, strict=True):
            self.assertAlmostEqual(a, b, places=12)

    def verify(self, sequence, delay=3, **params):
        outputs = {}
        for method in ("joint", "product"):
            spec = Model(method=method, **params)
            learner = Filter(spec, delay=delay)
            arrivals = []
            outputs[method] = []
            for view in sequence:
                arrivals.extend(view.arrivals)
                moments, probabilities = oracle(view.history, arrivals, spec, delay)
                got = learner.observe(view)
                self.agree(got, moments)
                self.agree(information(spec, got, view.context),
                           mutual(probabilities, spec, view.context))
                outputs[method].append(got)
        return outputs

    def test_cross_context_pending_and_expired_hint(self):
        seq = tuple(views([1, 1, 0, 1, 0, 0, 1], {
            2: [(True, (0, 1), 1), (False, (0, 1), None)],
            3: [(False, (0, 1, 2), 2)],
            4: [(True, (0, 2, 3), 0)],
            6: [(True, (3, 4), 3), (True, (3, 4, 5), 5)]}))
        out = self.verify(seq)
        self.assertGreater(max(abs(x - y) for x, y in zip(out["joint"][-1], out["product"][-1])), .001)
        self.verify(seq, hazard=1.)
        self.verify(seq, hazard=0., beta=0.)

    def test_capacity_updates_closed_assignment(self):
        # At t=2 either day might have received the positive. At t=3 day
        # 0 is closed, yet day 1's three negatives imply it must have gone to 0.
        seq = tuple(views([1, 1, 1, 0, 0], {
            2: [(True, (0, 1), 1)], 3: [(False, (1,), 1)] * 3}))
        out = self.verify(seq, delay=2, beta=0., hazard=0.)
        for row in out.values():
            self.assertAlmostEqual(row[2][2], .3 * .35)
            self.assertAlmostEqual(row[3][2], .35)
            self.assertAlmostEqual(row[3][4], -.35)

    def test_unambiguous_equal_and_no_echo_reinforcement(self):
        a = list(views([1, 0, 0, 0, 1, 1, 0, 0], {
            1: [(True, (0,), 0)], 3: [(True, (0,), None), (False, (1,), 1)],
            4: [(True, (1,), None)], 6: [(True, (4,), None)]}))
        results = self.verify(a)
        hard = Filter(Model(method="hard"), delay=3)
        for x, y, v in zip(results["joint"], results["product"], a):
            self.agree(x, y)
            self.agree(x, hard.observe(v))
        # An opposing reaction in the other context changes the shared b
        # likelihood by 1-beta**2. It cancels on day 4 when its source ties.
        self.assertAlmostEqual(results["joint"][3][2], .35 * (1 - 1 / 32)**3 / (1 - .25**2))
        self.assertAlmostEqual(results["joint"][4][2], .35 * (1 - 1 / 32)**4)

    def test_small_graph_property(self):
        rng = Random(324)
        for i in range(12):
            observations = {}
            for j in range(2, 8):
                sources = tuple(sorted(rng.sample(range(max(0, j-3), j), 2)))
                observations[j] = [(rng.random() < .5, sources, rng.choice((*sources, None)))]
            seq = tuple(views([rng.randrange(2) for _ in range(7)], observations))
            self.verify(seq, hazard=rng.random(), hint=.57, beta=.33, gamma=.31)

    def test_silence_and_hazard(self):
        sequence = list(views([0] * 10, {2: [(True, (0,), 0)]}))
        m = self.verify(sequence, hazard=.25)["joint"]
        self.assertEqual(m[1], (1.,) + (0.,) * 7)
        self.assertAlmostEqual(m[-1][2], -.35 * .75**10)
        self.assertAlmostEqual(m[-1][1], .25)
        self.assertEqual(m[-1][4], 0.)

    def test_guard_against_unknown_and_infeasible_histories(self):
        for kw in (dict(beta=-.1), dict(gamma=.8), dict(hint=1), dict(limit=0),
                   dict(strategy="ambiguous"), dict(hazard=float("nan"))):
            with self.assertRaises(ValueError):
                Model(**kw)
        table = [(1, [(True, (0,), None)] * 4), (1, [(False, (0,), 2)]),
                 (1, [(True, (0, 0), None)]), (1, [(1, (0,), None)]),
                 (2, [(True, (0,), None)])]
        for day, arrivals in table:
            with self.assertRaises(ValueError):
                learner = Filter(Model(), delay=1)
                for v in views([0] * day, {day: arrivals}):
                    learner.observe(v)
        for method in ("joint", "product"):
            with self.assertRaises(OverflowError):
                learner = Filter(Model(method=method, limit=1))
                for v in views([0, 1], {2: [(True, (0, 1), None)]}):
                    learner.observe(v)

    def test_only_authorized_actions_and_one_subject(self):
        v = next(views([], {}))
        for method, strategy in product(("joint", "product", "hard"), ("coin", "ids", "greedy")):
            model = Model(method=method, strategy=strategy)
            for x in (v._replace(can_randomize=False), v._replace(remaining=0),
                      v._replace(allowed=(1,), can_randomize=False, request=1),
                      v._replace(allowed=(0,), can_randomize=False, refusal=1)):
                learner = Policy(model)
                self.assertEqual(learner(x), Choice(x.allowed[0]))
                with self.assertRaises(ValueError):
                    learner(x)

    def test_audit_same_history_all_methods(self):
        sequence = list(views([1, 0, 0, 1, 1, 1, 0], {
            2: [(True, (0, 1), 1)], 3: [(False, (1,), None)] * 3,
            6: [(True, (2, 3, 5), 3)]}))
        audits = []
        for method in ("joint", "product", "hard"):
            policy = Policy(Model(method=method))
            snaps = []
            for v in sequence:
                v = v._replace(history=tuple(m._replace(explore=True, p_ask=.5) for m in v.history))
                policy(v)
                snaps.append(policy.audit.snapshot)
            audits.append(snaps)
        self.assertEqual(audits[0], audits[1])
        self.assertEqual(audits[1], audits[2])


if __name__ == "__main__":
    unittest.main()
