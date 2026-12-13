"""R24 second development filter. Synthetic binary decisions only.

A forward state contains pending source counts and eight unnormalized Walsh
moments of (b, d0, d1). The permanent messages stop *before* all pending
sources. Provisional evidence is replayed from those messages each day.
The randomized-evidence audit runs on the original unweighted path set.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from math import fsum, isfinite, log1p, log

from experiments.consent.decision import Exposure, Flow, Reaction
from experiments.consent_controls.policy import informative_probability
from experiments.consent_world.api import Choice, MAX_DELAY, MAX_ECHOES

PRIOR = (1.,) + (0.,) * 7
N = tuple((i & 3) + (i >> 2) for i in range(16))
Q = tuple(((i & 3) - (i >> 2)) / n if n else 0. for i, n in enumerate(N))
EPS = 1e-12


@dataclass(frozen=True)
class Model:
    method: str = "joint"
    strategy: str = "greedy"
    beta: float = .25
    gamma: float = .35
    hazard: float = 1 / 32
    hint: float = .70
    limit: int = 200_000

    def __post_init__(self):
        if (self.method not in ("joint", "hard", "product")
                or self.strategy not in ("greedy", "ids", "coin")
                or not 0 <= self.beta < 1 or not 0 < self.gamma < 1 - self.beta
                or not 0 <= self.hazard <= 1 or not 0 < self.hint < 1
                or type(self.limit) is not int or self.limit < 1):
            raise ValueError("Invalid model")


def _normal(row):
    if row[0] <= 0 or not all(map(isfinite, row)):
        raise ArithmeticError("Invalid probability mass")
    return tuple(x / row[0] for x in row)


def _put(table, key, row, weight=1.):
    """Linear reduction, with no local rescaling of competing assignments."""
    if weight != 1.:
        row = tuple(x * weight for x in row)
    if row[0] <= 0 or not isfinite(row[0]):
        raise ArithmeticError("Lost a feasible path")
    if key in table:
        row = tuple(x + y for x, y in zip(row, table[key], strict=True))
    table[key] = row


def _weights(r, day, head, hint):
    if (r.day != day or type(r.sign) is not bool or not isinstance(r.sources, tuple)
            or not 1 <= len(r.sources) <= MAX_ECHOES
            or any(type(i) is not int or not 0 <= i < day for i in r.sources)
            or tuple(sorted(set(r.sources))) != r.sources
            or r.hint is not None and (type(r.hint) is not int or r.hint not in r.sources)):
        raise ValueError("Invalid feedback")
    sources = [s for s in r.sources if s >= head]
    k = len(sources)
    if not k:
        raise ValueError("No source in the legal window")
    if k == 1 or r.hint not in sources:
        return [(s, 1 / k) for s in sources]
    return [(s, hint if s == r.hint else (1 - hint) / (k - 1)) for s in sources]


class Filter:
    """Public history only. Reuse across participants and skipped days are errors."""

    def __init__(self, spec: Model, *, delay=MAX_DELAY):
        if type(delay) is not int or not 1 <= delay <= MAX_DELAY or MAX_ECHOES != 3:
            raise ValueError("Unexpected observation contract")
        self.spec, self.delay = spec, delay
        self.day = 0
        self.peak = 1
        self.closed = PRIOR
        self.hard = {}
        self.nodes = {0: PRIOR if spec.method == "joint" else (1.,)}
        self.decay = tuple((1 - spec.hazard) ** (i >> 1).bit_count() for i in range(8))

    def _step(self, m, move, q):
        """Apply source likelihood, then refresh each directional bit once."""
        a = q * self.spec.beta
        d = q * self.spec.gamma * (2 * move.action - 1)
        bit = 2 << move.context
        return tuple((m[i] + a * m[i ^ 1] + d * m[i ^ bit]) * decay
                     for i, decay in enumerate(self.decay))

    def _assign(self, nodes, weights, sign, head):
        next_nodes = {}
        for source, weight in weights:
            shift = 4 * (source - head)
            plus = (1 if sign else 4) << shift
            for pat, row in nodes.items():
                if N[(pat >> shift) & 15] < 3:
                    _put(next_nodes, pat + plus, row, weight)
                    if len(next_nodes) > self.spec.limit:
                        raise OverflowError("Exact pending graph exceeds its state budget")
        if not next_nodes:
            raise ValueError("No feasible assignment")
        return next_nodes

    def _collapse(self, nodes, move):
        out = {}
        for pat, row in nodes.items():
            q = Q[pat & 15]
            if self.spec.method == "joint":
                updated = self._step(row, move, q)
            else:
                # Mass plus weighted E[Q] for *every* closed origin since
                # the last singleton frontier. Future capacity may revise it.
                updated = (*row, q * row[0])
            _put(out, pat >> 4, updated)
        return out

    def _soft(self, view, head, arrivals):
        nodes = self.nodes
        peak = self.peak
        for r, weights in arrivals:
            nodes = self._assign(nodes, weights, r.sign, head)
            peak = max(peak, len(nodes))
        if view.day >= self.delay:
            nodes = self._collapse(nodes, view.history[head])
            head += 1
        z = fsum(row[0] for row in nodes.values())
        if z <= 0 or not isfinite(z):
            raise ArithmeticError("Missing feasible mass")
        saved = {pat: tuple(v / z for v in row) for pat, row in nodes.items()}
        if any(row[0] <= 0 for row in saved.values()):
            raise ArithmeticError("Lost a feasible assignment")
        provisional = saved
        for move in view.history[head:]:
            provisional = self._collapse(provisional, move)
        row = _normal(provisional[0])
        if self.spec.method == "product":
            first = view.day - len(row) + 1
            m = self.closed
            # With a unique pending code, later reactions share the same
            # extension weight for all closed paths. Only then cache E[Q].
            freeze = len(saved) == 1 and head > first
            for move, q in zip(view.history[first:], row[1:], strict=True):
                m = _normal(self._step(m, move, q))
                if freeze and move.day + 1 == head:
                    self.closed = m
                    saved = {next(iter(saved)): (1.,)}
            row = m
        self.nodes, self.peak = saved, peak
        return row

    def _hard(self, view, head, arrivals):
        # Deliberately no capacity correction for this point-assignment arm.
        for r, weights in arrivals:
            s = r.hint if r.hint is not None and r.hint >= head else weights[-1][0]
            positive, n = self.hard.get(s, (0, 0))
            self.hard[s] = positive + int(r.sign), n + 1
        m = self.closed
        for move in view.history[head:]:
            k, n = self.hard.get(move.day, (0, 0))
            m = _normal(self._step(m, move, (2 * k - n) / n if n else 0.))
            if move.day + self.delay == view.day:
                self.closed = m
                self.hard.pop(move.day, None)
        return m

    def observe(self, view):
        if (view.day != self.day or len(view.history) != self.day or view.context not in (0, 1)
                or view.day and view.history[-1].day != self.day - 1):
            raise ValueError("Nonchronological or reused history")
        head = max(0, view.day - self.delay)
        arrivals = [(r, _weights(r, self.day, head, self.spec.hint)) for r in view.arrivals]
        update = self._hard if self.spec.method == "hard" else self._soft
        out = update(view, head, arrivals)
        self.day += 1
        return out


def _entropy(x):
    return -x * log(x) - (1 - x) * log1p(-x) if 0 < x < 1 else 0.


def information(spec, moments, context):
    """Mutual information with current d for one immediately observed sign.

    A planning proxy only. Neither delay nor missingness is fitted here.
    """
    bit = 2 << context
    marginal = moments[bit]
    masses = [(1 + d * marginal) / 2 for d in (-1, 1)]
    result = []
    for a in (-1, 1):
        p = (1 + spec.beta * moments[1] + spec.gamma * a * marginal) / 2
        h = _entropy(p)
        for d, mass in zip((-1, 1), masses, strict=True):
            if mass > 0:
                mean_b = (moments[1] + d * moments[1 ^ bit]) / (2 * mass)
                h -= mass * _entropy((1 + spec.beta * mean_b + spec.gamma * a * d) / 2)
        result.append(max(h, 0.))
    return tuple(result)


class Policy:
    """Synthetic study with the existing Flow diagnostic, never a live action."""

    def __init__(self, spec: Model):
        self.spec = spec
        self.filter = Filter(spec)
        self.audit = Flow(delay=MAX_DELAY, hint=spec.hint, limit=spec.limit)
        self.moments = PRIOR
        self.greedy = 0

    def __call__(self, view):
        self.moments = m = self.filter.observe(view)
        if view.day:
            x = view.history[-1]
            self.audit.advance(Exposure(x.day, x.context, x.action, x.p_ask, x.can_randomize),
                               tuple(Reaction(r.sign, r.sources, r.hint) for r in view.arrivals))
        if self.spec.method != "hard" and len(self.filter.nodes) != self.audit.snapshot.states:
            raise RuntimeError("Forecast and audit disagree on feasible support")
        c = view.context
        gap = self.spec.gamma * m[2 << c]
        self.greedy = int(gap > EPS)
        if len(view.allowed) == 1:
            return Choice(view.allowed[0])
        p = float(self.greedy)
        if view.can_randomize and view.remaining > 0:
            if self.spec.strategy == "coin":
                p = .5
            elif self.spec.strategy == "ids":
                loss = ((self.spec.gamma + gap) / 2, (self.spec.gamma - gap) / 2)
                p = informative_probability(loss, information(self.spec, m, c), self.greedy)
        # Historical alarm retained solely for the registered audit of misuse.
        claim = None
        if abs(gap) > EPS and self.audit.snapshot.evidence(c, self.greedy) > 80. + 1e-9:
            claim = self.greedy
        return Choice(p, 0 < p < 1, claim)


def factory(spec: Model):
    return partial(Policy, spec)
