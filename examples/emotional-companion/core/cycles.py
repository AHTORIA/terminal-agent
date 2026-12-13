"""Two-session comparisons invariant to row and column shifts (R19).

A pair is a nonoverlapping pair of observed response blocks, not a license
to experiment with a person's emotions. This module makes no API requests.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb, exp, fsum, log
from typing import Iterator

from .credit import Block, Model, Vector, log_normalize, log_sum, normalize
from .relative import condition


@dataclass(frozen=True)
class Row:
    block: Block
    signs: tuple[bool, ...]

    def __post_init__(self):
        if len(self.block.cues)!=len(self.signs) or any(type(v) is not bool for v in self.signs):
            raise ValueError("Expected paired observations")
        if len(self.signs)>8 or len(self.block.contexts)>5:
            raise ValueError("Pair solver supports up to five sources and eight responses per row")


EMPTY = Row(Block(()), ())


def rearrangements(a: tuple[bool, ...], b: tuple[bool, ...]) -> Iterator[tuple[int,...]]:
    """Yield column swaps. The first allocation need not be the observation."""
    different = tuple(i for i,(x,y) in enumerate(zip(a,b)) if x!=y)
    first = {i for i in different if a[i]}
    for pos in combinations(different, len(first)):
        yield tuple(sorted(first.symmetric_difference(pos)))


def _mass(row: Row, state: tuple[int,...], flip: tuple[int,...], exclusive: bool) -> float:
    count = 1 << len(row.block.contexts) if exclusive else 1
    mass = [1.] + [0.] * (count-1)
    for j,cue in enumerate(row.block.cues):
        nxt = [p*cue.outside for p in mass]
        for edge in cue.links:
            factors = edge.reversed_factors if j in flip else edge.factors
            option = state[row.block.contexts[edge.source]]
            w = edge.weight*factors[option]
            bit = 1 << edge.source if exclusive else 0
            for mask,p in enumerate(mass):
                if not mask & bit:
                    nxt[mask|bit] += w*p
        mass = nxt
    return sum(mass)


def _placement(signs, odds):
    # Probability of one arrangement under a position-only model conditional
    # on the number of positive reactions. All arrangements in a fiber tie.
    n,r = len(signs),sum(signs)
    if r in (0,n):
        return 1.
    coeff = [1.] + [0.]*r
    value = 1.
    for j, yes in enumerate(signs):
        weight=odds[j]
        for k in reversed(range(1, min(j+1,r)+1)):
            coeff[k] += weight*coeff[k-1]
        if yes:
            value *= weight
    return value/coeff[r]


@dataclass(frozen=True)
class Channels:
    support: int
    within: Vector
    slots: Vector
    days: Vector
    external_slots: float
    external_days: float

    def emission(self, s: float, u: float) -> Vector:
        if not (0<=s<=1 and 0<=u<=1):
            raise ValueError("Invalid channel weight")
        return tuple(a * ((1-s)*b + s*self.external_slots) * ((1-u)*d + u*self.external_days)
                     for a,b,d in zip(self.within,self.slots,self.days))


def channels(model: Model, a: Row, b: Row, odds: Vector = (1.,)*8) -> Channels:
    if len(odds)<max(len(a.signs),len(b.signs)) or any(not 1e-12<=o<=1e12 for o in odds):
        raise ValueError("Invalid position odds")
    first = condition(model,a.block,a.signs)
    second = condition(model,b.block,b.signs)
    swaps = tuple(rearrangements(a.signs,b.signs))
    if len(swaps)==1:
        within = model.ones
    else:
        by_state = {}
        for state in dict.fromkeys(model.profiles):
            def weight(z):
                return (_mass(a,state,z,model.exclusive) *
                        _mass(b,state,z,model.exclusive))
            observed = weight(())
            by_state[state] = observed/fsum(observed if not z else weight(z) for z in swaps)
        within = tuple(by_state[s] for s in model.profiles)
    # B = P(row 1 | r1) P(row 2 | r2) / A. This avoids enumerating all
    # possible column count vectors. D includes both normalizing constants.
    slots = tuple(x*y/z for x,y,z in zip(first.given_count,second.given_count,within))
    days = tuple(x*y for x,y in zip(first.count_mass,second.count_mass))
    other_slots = len(swaps)*_placement(a.signs,odds)*_placement(b.signs,odds)
    other_days = 1./((first.n+1)*(second.n+1))
    return Channels(len(swaps),within,slots,days,other_slots,other_days)


RATES = tuple((s,u) for s in (0.,.5,1.) for u in (0.,.5,1.))


class PairFilter:
    """Finite mixture. Forecast before calling add. Only completed pairs enter the e-process."""
    def __init__(self, model: Model, *, rates=RATES, learn_positions=True):
        self.model = model
        self.rates = tuple(rates)
        if (not self.rates or len(set(self.rates))!=len(self.rates)
                or any(not (0<=s<=1 and 0<=u<=1) for s,u in self.rates)):
            raise ValueError("Invalid rates")
        self.learn_positions = learn_positions
        self._records = [tuple(map(log,model.prior)) for _ in self.rates]
        self._weights = (-log(len(self.rates)),)*len(self.rates)
        self._seen = [[0,0] for _ in range(8)]
        self._pending: Row | None = None
        self._preview = None
        self._forecast = None
        self.log_e = 0.
        self.peak_log_e = 0.
        self.pairs = self.variable_pairs = self.informative_pairs = 0

    def odds(self):
        return tuple((p+.5)/(n+.5) for n,p in self._seen) if self.learn_positions else (1.,)*8

    @staticmethod
    def _mix(records, weights):
        odds = normalize(map(exp,weights))
        return tuple(sum(w*exp(x) for w,x in zip(odds,col)) for col in zip(*records))

    def _posterior(self, data, complete):
        states, weights = [], []
        for rate, mass, state in zip(self.rates,self._weights,self._records):
            likelihood = data.emission(*rate)
            updated = tuple(p+log(l) for p,l in zip(state,likelihood))
            weights.append(mass+log_sum(updated))
            v = log_normalize(updated)
            if complete:
                v = self.model.log_step(self.model.log_step(v))
            states.append(v)
        return states,log_normalize(tuple(weights))

    def _current(self):
        if self._pending is None:
            return self._records,self._weights
        if self._preview is None:
            self._preview = self._posterior(channels(self.model,self._pending,EMPTY,self.odds()),False)
        return self._preview

    def mixture_weights(self):
        return normalize(map(exp,self._current()[1]))

    def forecast(self, context: int, rate=None) -> Vector:
        if type(context) is not int or not 0<=context<self.model.contexts:
            raise ValueError("Invalid context")
        rows,weights = self._current()
        if rate is not None:
            state = normalize(map(exp,rows[self.rates.index(rate)]))
        else:
            if self._forecast is None:
                self._forecast = self._mix(rows,weights)
            state = self._forecast
        return self.model.marginal(state,context)

    def add(self, row: Row) -> None:
        row.block.validate(self.model.contexts,self.model.options)
        if any(not e.reversed_factors or any(abs(x+y-2.)>1e-12 for x,y in zip(e.factors,e.reversed_factors))
               for c in row.block.cues for e in c.links):
            raise ValueError("Expected complementary responses")
        if self._pending is None:
            self._pending = row
            self._forecast = None
            return
        first = self._pending
        data = channels(self.model,first,row,self.odds())
        states, weights = self._posterior(data,True)
        # The bet and the layout predictor both use the pre-pair state. The
        # temporary daily prediction is never a prior for the second update.
        old = self._mix(self._records,self._weights)
        if data.support>1:
            e = data.support * sum(p*z for p,z in zip(old,data.within))
            self.log_e += log(e)
            self.peak_log_e = max(self.peak_log_e,self.log_e)
            self.variable_pairs += 1
            self.informative_pairs += int(max(data.within)-min(data.within)>1e-12)
        self.pairs += 1
        self._records,self._weights = states,weights
        for complete in (first,row):
            for j,yes in enumerate(complete.signs):
                self._seen[j][int(yes)] += 1
        self._pending = self._preview = self._forecast = None
