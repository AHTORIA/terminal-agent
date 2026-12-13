"""Day-level conditional evidence on uncertain response links, R17.

Rows are ordered outcomes in one completed block. A link's factors correspond
to the observed sign, reversed_factors to its opposite. Their sum is two so
the baseline is a fair binary observation. No language model, text or store.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import comb, exp, isclose, log
from typing import Sequence

from .credit import Block, Model, Vector, log_normalize, log_sum, normalize


def _row_sum(block: Block, positive: tuple[bool, ...], state: tuple[int, ...],
             exclusive: bool) -> tuple[float, Vector]:
    """Numerator and all coefficients in one sweep, without enumerating signs."""
    masks = 1 << len(block.contexts) if exclusive else 1
    mass = [1.] + [0.] * (masks - 1)
    coeffs = [[1.]] + [[0.] for _ in range(masks - 1)]
    for j, (obs, yes) in enumerate(zip(block.cues, positive, strict=True)):
        edges = [(0, obs.outside, 1., 1.)]
        for edge in obs.links:
            option = state[block.contexts[edge.source]]
            hit, opposite = edge.factors[option], edge.reversed_factors[option]
            edges.append((1 << edge.source if exclusive else 0, edge.weight, hit, opposite))
        nxt = [0.] * masks
        columns = [[0.] * (j+2) for _ in range(masks)]
        for mask, p in enumerate(mass):
            if not p:
                continue
            for bit, weight, seen, flip in edges:
                if mask & bit:
                    continue
                dest = mask | bit
                nxt[dest] += p * weight * seen
                b, a = (seen, flip) if yes else (flip, seen)
                a *= weight
                b *= weight
                column = columns[dest]
                for r, val in enumerate(coeffs[mask]):
                    column[r] += a * val
                    column[r+1] += b * val
        mass, coeffs = nxt, columns
    return sum(mass), tuple(map(sum, zip(*coeffs)))


@dataclass(frozen=True)
class Evidence:
    n: int
    r: int
    given_count: Vector
    count_mass: Vector

    def emission(self, external: float) -> Vector:
        if not 0 <= external <= 1:
            raise ValueError("Bad mixture")
        return tuple(p * ((1-external)*q + external/(self.n+1))
                     for p, q in zip(self.given_count, self.count_mass))


def condition(model: Model, block: Block, positive: tuple[bool, ...]) -> Evidence:
    block.validate(model.contexts, model.options)
    if len(block.cues) != len(positive) or any(type(y) is not bool for y in positive):
        raise ValueError("Each row requires an observed sign")
    for obs in block.cues:
        for edge in obs.links:
            if not edge.reversed_factors or not all(isclose(x+y, 2., rel_tol=1e-12)
                    for x,y in zip(edge.factors, edge.reversed_factors)):
                raise ValueError("Each edge needs normalized complementary readings")
    r, n = sum(positive), len(positive)
    by_state = {}
    for state in dict.fromkeys(model.profiles):
        z, poly = _row_sum(block, positive, state, model.exclusive)
        # Extreme counts imply exactly one arrangement. Compute it exactly
        # to avoid numerical preference creep on very long one-sided streams.
        by_state[state] = (1. if r in (0,n) else z/poly[r], poly[r]/sum(poly))
    conditional, mass = zip(*(by_state[state] for state in model.profiles))
    return Evidence(n, r, conditional, mass)


class RelativeFilter:
    """Joint filter over latent preferences, structure, hazards and nuisance rate.

    This is a decision aid, never permission to contact someone or discuss an
    experience. A deletion requires a fresh filter and an authorized replay.
    """
    def __init__(self, model: Model, rates: Sequence[float] = (0., .5, 1.)):
        self.model, self.rates = model, tuple(rates)
        if len(set(self.rates)) != len(self.rates) or not self.rates or not all(0 <= k <= 1 for k in rates):
            raise ValueError("Invalid mixture rates")
        self._log_weights = (-log(len(self.rates)),)*len(self.rates)
        self._log_states = [tuple(map(log,model.prior)) for _ in self.rates]
        self.log_e = 0.
        self.maximum_log_e = 0.
        self.days = 0

    @property
    def weights(self):
        return normalize(map(exp,self._log_weights))

    @property
    def states(self):
        return tuple(normalize(map(exp,s)) for s in self._log_states)

    def mixture(self) -> Vector:
        weights = self.weights
        return tuple(sum(w*p for w,p in zip(weights, col)) for col in zip(*self.states))

    def forecast(self, context: int, *, rate: float | None = None) -> Vector:
        if type(context) is not int or not 0 <= context < self.model.contexts:
            raise ValueError("Invalid context")
        distribution = (self.mixture() if rate is None else
                        normalize(map(exp,self._log_states[self.rates.index(rate)])))
        return self.model.marginal(distribution, context)

    def add(self, block: Block, positive: tuple[bool, ...]) -> None:
        self.update(condition(self.model, block, positive))

    def update(self, e: Evidence) -> None:
        """Consume one completed block, in chronological order, only once."""
        if (len(self.model.prior) != len(e.given_count) or len(e.given_count) != len(e.count_mass)
                or not all(0 < x <= 1. + 1e-12 for x in (*e.given_count, *e.count_mass))
                or not 0 <= e.r <= e.n <= 12):
            raise ValueError("Malformed evidence")
        states, weights = [], []
        for rate, mass, state in zip(self.rates, self._log_weights, self._log_states):
            likelihood = e.emission(rate)
            posterior = tuple(p+log(q) for p,q in zip(state, likelihood))
            weights.append(mass + log_sum(posterior))
            states.append(self.model.log_step(log_normalize(posterior)))
        weights = log_normalize(tuple(weights))
        # Fixed-in-advance predictive weights, before updating on this block.
        value = comb(e.n, e.r) * sum(p*q for p,q in zip(self.mixture(), e.given_count))
        if e.r not in (0,e.n):
            self.log_e += log(value)
            self.maximum_log_e = max(self.maximum_log_e, self.log_e)
        self._log_states = states
        self._log_weights = weights
        self.days += 1
