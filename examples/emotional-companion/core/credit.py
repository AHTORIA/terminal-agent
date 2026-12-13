"""Finite preference filtering under disputed feedback attribution (R16).

This module knows nothing about messages, user IDs or permissions. Callers must
apply explicit requests and withdrawal separately. Link weights and response
potentials are fixed inputs, not rewards learned by the filter. No dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import exp, fsum, inf, isclose, isfinite, log, log1p
from typing import Iterable, Iterator, Literal

Vector = tuple[float, ...]
Guard = Literal["point", "cue", "day", "delete", "repair"]
TOL = 1e-12


@dataclass(frozen=True)
class Link:
    source: int
    weight: float
    factors: Vector
    reversed_factors: Vector = ()  # alternate reading of the same observation


@dataclass(frozen=True)
class Cue:
    outside: float
    links: tuple[Link, ...] = ()


@dataclass(frozen=True)
class Block:
    contexts: tuple[int, ...]
    cues: tuple[Cue, ...] = ()

    def validate(self, contexts: int, options: int) -> None:
        if len(self.contexts) > 8 or len(self.cues) > 12:
            raise ValueError("Block exceeds the exact solver's limits")
        if any(type(c) is not int or not 0 <= c < contexts for c in self.contexts):
            raise ValueError("Invalid context")
        for cue in self.cues:
            if not 1e-6 <= cue.outside <= 1:
                raise ValueError("A nonzero unmatched branch is required")
            if not isclose(cue.outside + fsum(e.weight for e in cue.links), 1., rel_tol=TOL):
                raise ValueError("Cue mass must sum to one")
            if len({e.source for e in cue.links}) != len(cue.links):
                raise ValueError("Repeated source within cue")
            for e in cue.links:
                if type(e.source) is not int or not 0 <= e.source < len(self.contexts) or not 0 < e.weight <= 1:
                    raise ValueError("Invalid link")
                for vec in ((e.factors, e.reversed_factors) if e.reversed_factors else (e.factors,)):
                    if len(vec) != options or not all(1e-3 <= x <= 1e3 for x in vec):
                        raise ValueError("Invalid observation potential")


@dataclass(frozen=True)
class Evidence:
    value: Vector
    omitted: tuple[Vector, ...]
    # Alternatives include the forced source with its actual and optional
    # reversed reading. Each is an endpoint, not an estimated probability.
    forced: tuple[tuple[Vector, ...], ...]


def _single(block: Block, profile: tuple[int, ...], exclusive: bool, repairs: bool):
    """One forward and one reverse sweep. Return Z and row-retraction values."""
    n_masks = 1 << len(block.contexts) if exclusive else 1
    rows = []
    states = [[1.] + [0.] * (n_masks - 1)]
    for cue in block.cues:
        edges = []
        for edge in cue.links:
            option = profile[block.contexts[edge.source]]
            values = (edge.factors[option],)
            if edge.reversed_factors:
                values += (edge.reversed_factors[option],)
            edges.append((1 << edge.source if exclusive else 0, edge.weight * values[0], values))
        rows.append((cue.outside, edges))
        prev = states[-1]
        cur = [p * cue.outside for p in prev]
        for bit, weight, _ in edges:
            for mask, p in enumerate(prev):
                if not mask & bit:
                    cur[mask | bit] += weight * p
        states.append(cur)
    total = sum(states[-1])
    drops, forced = [], []
    right = [1.] * n_masks
    for j in reversed(range(len(rows))):
        outside, edges = rows[j]
        left = states[j]
        drops.append(sum(x * y for x, y in zip(left, right)))
        before = [outside * x for x in right]
        changes = []
        for bit, weight, values in edges:
            coefficient = 0.
            for mask, p in enumerate(left):
                if not mask & bit:
                    other = right[mask | bit]
                    before[mask] += weight * other
                    if repairs:
                        coefficient += p * other
            if repairs:
                changes.extend(coefficient * v for v in values)
        forced.append(changes)
        right = before
    return total, drops[::-1], forced[::-1]


def normalize(v: Iterable[float]) -> Vector:
    row = tuple(v)
    z = sum(row)
    if not z > 0 or not isfinite(z):
        raise ArithmeticError("Cannot normalize state mass")
    return tuple(x / z for x in row)


def log_sum(v: Vector) -> float:
    largest = max(v)
    if largest == -inf:
        return -inf
    return largest + log(sum(exp(x-largest) for x in v))


def log_normalize(v: Vector) -> Vector:
    total = log_sum(v)
    if not isfinite(total):
        raise ArithmeticError("No finite log probability")
    return tuple(a-total for a in v)


def _plus(a: float, b: float) -> float:
    if b>a:
        a,b=b,a
    return a if b == -inf else a + log1p(exp(b-a))


class Model:
    """Mixture of shared and separate preference profiles with reset hazards."""

    def __init__(self, contexts: int = 2, options: int = 2,
                 hazards: Vector = (.02, .20), shared: float = .5, *,
                 exclusive: bool = True, repairs: bool = False):
        if not (1 <= contexts <= 5 and 2 <= options <= 6) or options ** contexts > 128:
            raise ValueError("Unsupported state space")
        if not hazards or len(hazards) > 8 or not all(0 <= h <= 1 for h in hazards):
            raise ValueError("Invalid reset hazards")
        if not 0 <= shared <= 1:
            raise ValueError("Invalid mixture")
        self.contexts = contexts
        self.options = options
        self.exclusive = exclusive
        self.repairs = repairs
        profiles, prior, groups = [], [], []
        for tied, mass in ((True, shared), (False, 1. - shared)):
            if mass == 0:
                continue
            choices = ([(k,) * contexts for k in range(options)] if tied
                       else list(product(range(options), repeat=contexts)))
            for h in hazards:
                start = len(profiles)
                profiles.extend(choices)
                prior.extend([mass / (len(choices) * len(hazards))] * len(choices))
                groups.append((start, len(profiles), h, tied))
        self.profiles = tuple(profiles)
        self.groups = tuple(groups)
        self.prior = normalize(prior)
        self.ones = (1.,) * len(prior)
        self.masks = tuple(tuple(tuple(float(state[c] == a) for state in profiles)
                                 for a in range(options)) for c in range(contexts))

    def compile(self, block: Block) -> Evidence:
        block.validate(self.contexts, self.options)
        by_profile = {x: _single(block, x, self.exclusive, self.repairs)
                      for x in dict.fromkeys(self.profiles)}
        values, omitted, forced = zip(*(by_profile[x] for x in self.profiles))
        return Evidence(values, tuple(zip(*omitted)), tuple(tuple(zip(*a)) for a in zip(*forced)))

    def step(self, state: Vector) -> Vector:
        # Each diagonal-plus-rank-one block is symmetric. Thus this same map
        # propagates a forward distribution or a backward value vector.
        result = []
        for start, end, hazard, _ in self.groups:
            group = state[start:end]
            avg = hazard * sum(group) / (end - start)
            result.extend((1. - hazard) * p + avg for p in group)
        return tuple(result)

    def log_step(self, values: Vector) -> Vector:
        """Never permanently discard a rare profile or structural hypothesis."""
        result = []
        for start,end,h,_ in self.groups:
            group = values[start:end]
            if h == 0.:
                result.extend(group)
                continue
            fresh = log_sum(group) + log(h) - log(end-start)
            keep = log1p(-h) if h<1 else -inf
            result.extend(_plus(v+keep, fresh) for v in group)
        return tuple(result)

    def marginal(self, state: Vector, context: int) -> Vector:
        return tuple(sum(p * x for p, x in zip(state, mask)) for mask in self.masks[context])


@dataclass(frozen=True)
class Alternative:
    block: int
    cue: int
    variant: int  # -1 = entire block off, 0 = omitted, >=1 = forced link endpoint
    probabilities: Vector


@dataclass(frozen=True)
class Choice:
    action: int
    candidate: int
    support: float
    margin: float
    witness: tuple[int, int, int] | None


class Filter:
    """Growing sequence for one person and one typed axis of a policy.

    To physically remove an input, discard this instance and rebuild from the
    permitted records. The prefix and response coefficients ARE derived data.
    """

    def __init__(self, model: Model):
        self.model = model
        self.history: list[tuple[Vector, Evidence]] = []
        self._log_next = tuple(map(log,model.prior))

    @property
    def next(self) -> Vector:
        return normalize(map(exp,self._log_next))

    def add(self, block: Block) -> None:
        e = self.model.compile(block)
        after = log_normalize(tuple(p + log(z) for p, z in zip(self._log_next,e.value)))
        self.history.append((self._log_next, e))
        self._log_next = self.model.log_step(after)

    def _context(self, context: int):
        if type(context) is not int or not 0 <= context < self.model.contexts:
            raise ValueError("Invalid context")

    def forecast(self, context: int) -> Vector:
        self._context(context)
        return self.model.marginal(self.next, context)

    def alternatives(self, context: int, guard: Guard = "delete") -> Iterator[Alternative]:
        self._context(context)
        if guard not in ("point", "cue", "day", "delete", "repair"):
            raise ValueError("Unknown uncertainty set")
        if guard == "repair" and not self.model.repairs:
            raise ValueError("Enable the repair sweep on the model")
        if guard == "point":
            return
        m = self.model
        # Carry one backward message per action. Do not normalize each action
        # separately, which would change posterior odds.
        suffix = tuple(m.log_step(tuple(0. if bit else -inf for bit in a)) for a in m.masks[context])
        for b in reversed(range(len(self.history))):
            left, e = self.history[b]
            if e.omitted:
                candidates = []
                if guard != "cue":
                    candidates.append((-1, -1, m.ones))
                if guard != "day":
                    for j, drop in enumerate(e.omitted):
                        candidates.append((j, 0, drop))
                        if guard == "repair":
                            candidates.extend((j, v, a) for v, a in enumerate(e.forced[j], 1))
                for j, v, z in candidates:
                    joint = tuple(p+log(q) for p,q in zip(left,z))
                    totals = tuple(log_sum(tuple(p+q for p,q in zip(joint,row))) for row in suffix)
                    probs = tuple(map(exp,log_normalize(totals)))
                    yield Alternative(b, j, v, probs)
            if b:
                messages = [m.log_step(tuple(p+log(q) for p,q in zip(row,e.value))) for row in suffix]
                scale = max(map(max, messages))
                suffix = tuple(tuple(p-scale for p in row) for row in messages)

    def choose(self, context: int, incumbent: int, guard: Guard = "delete", *,
               threshold: float = 0.) -> Choice:
        if (type(incumbent) is not int or not 0 <= incumbent < self.model.options
                or not 0 <= threshold <= 1):
            raise ValueError("Invalid comparison")
        base = self.forecast(context)
        margins = [p - base[incumbent] for p in base]
        witnesses = [None] * len(base)
        for alt in self.alternatives(context, guard):
            for a, p in enumerate(alt.probabilities):
                margin = p - alt.probabilities[incumbent]
                if margin < margins[a]:
                    margins[a] = margin
                    witnesses[a] = (alt.block, alt.cue, alt.variant)
        candidate = max((a for a in range(len(base)) if a != incumbent),
                        key=lambda a: (margins[a], base[a], -a))
        selected = candidate if margins[candidate] > threshold + TOL else incumbent
        return Choice(selected, candidate, base[candidate] - base[incumbent],
                      margins[candidate], witnesses[candidate])
