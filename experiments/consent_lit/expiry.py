"""Exact R24 evidence with calendar expiry. Purely synthetic, no policy imports.

For each count pattern, context and direction keep a Pareto set of pairs
(unadjusted current capital, last admissible date of any past prefix).
A low-capital witness with a *later* expiry cannot replace a high-capital
witness with an earlier expiry. The path order is partial, not lexicographic.
"""
from __future__ import annotations

from bisect import bisect_left
from fractions import Fraction as F

# A pending source stores #positive + 4 * #negative. Only legal digits are used.
COUNTS = tuple((i & 3) + (i >> 2) for i in range(16))
SIGNS = tuple((i & 3) - (i >> 2) for i in range(16))
ONE = ((F(1), -1),)
INITIAL = (ONE,) * 4


def frontier(pairs):
    """For ascending capital, keep only strict new minima in expiry date."""
    kept = []
    for capital, expiry in sorted(pairs):
        if not kept or expiry < kept[-1][1]:
            kept.append((capital, expiry))
    if not kept:
        raise ValueError("Missing feasible path")
    return tuple(kept)


def merge(table, code, row, limit):
    previous = table.get(code)
    if previous is None:
        if len(table) >= limit:
            raise OverflowError("Exceeded exact state budget")
        table[code] = row
        return
    if previous != row:
        table[code] = tuple(a if a == b else frontier(a + b)
                            for a, b in zip(previous, row, strict=True))


def apply(row, trial, code, pending):
    if trial is None:
        return row
    axis, boundaries, first_date, factors = trial
    out = list(row)
    for i, factor in enumerate(factors[pending][code], axis):
        points = []
        for old, end in row[i]:
            new = old * factor
            # Strictly exceed K*D_j(t). Equality has no evidential value.
            last = bisect_left(boundaries, new, lo=first_date) - 1
            points.append((new, max(end, last if last >= first_date else -1)))
        out[i] = frontier(points)
    return tuple(out)


class Expiry:
    """Alarm at decision t iff every completion has a prefix valid today.

    The horizon counts day zero. Rationals represent the exact supplied
    values. Use Fraction for thresholds, drift, bias and stakes. An observed
    float assignment probability is treated as its exact binary fraction.
    """
    def __init__(self, *, horizon, velocity, bias=0, delay=6, stake=F(3, 5),
                 threshold=F("80.000000001"), limit=200_000):
        if (type(horizon) is not int or horizon < 1 or type(delay) is not int or delay < 1
                or not 0 <= velocity <= 2 or not 0 <= bias <= 2 or not 0 < stake < 1
                or not threshold > 1 or type(limit) is not int or limit < 1):
            raise ValueError("Invalid expiry plan")
        self.horizon, self.delay, self.limit = horizon, delay, limit
        self.stake = F(stake)
        self.allowance = tuple(min(2, F(bias) + 2 * F(velocity) * i) for i in range(horizon))
        self.boundary = ((F(threshold),) * horizon,) * 2
        self._nodes = {0: INITIAL}
        self._pending = ()
        self.flags = (False,) * 4
        self.deadlines = (-1,) * 4
        self.day = 0
        self.peak = 1
        self.width = 1

    @property
    def states(self):
        return len(self._nodes)

    def _trial(self, move):
        p, a, c = move.probability, move.action, move.context
        if (type(move.day) is not int or move.day != self.day or self.day + 1 >= self.horizon
                or type(a) is not int or a not in (0, 1) or type(c) is not int or c not in (0, 1)
                or type(p) not in (int, float, F) or not 0 <= p <= 1 or type(move.permitted) is not bool
                or 0 < p < 1 and not move.permitted or p in (0, 1) and a != p):
            raise ValueError("Nonchronological, invalid or unauthorized exposure")
        if p in (0, 1):
            return None
        p = F(p)
        slope = self.stake * (a - p) / max(p, 1-p)
        penalty = self.stake * min(p, 1-p)
        boundary = tuple(x if i <= self.day else x * (1 + penalty * self.allowance[i-self.day])
                         for i, x in enumerate(self.boundary[c]))
        closed, open_ = {}, {}
        for k, (n, z) in enumerate(zip(COUNTS, SIGNS, strict=True)):
            if n <= 3:
                observed = slope * F(z, n) if n else F(0)
                low = slope * F(z - (3-n), 3)
                high = slope * F(z + (3-n), 3)
                closed[k] = (1 - observed, 1 + observed)
                open_[k] = (1 - max(low, high), 1 + min(low, high))
        return 2*c, boundary, self.day+1, (closed, open_)

    def _extend(self, nodes, t, head, r):
        refs = r.sources
        if (type(r.positive) is not bool or not isinstance(refs, tuple) or not 1 <= len(refs) <= 3
                or any(type(s) is not int or not 0 <= s < t for s in refs)
                or tuple(sorted(set(refs))) != refs or r.hint is not None
                and (type(r.hint) is not int or r.hint not in refs)):
            raise ValueError("Invalid reaction")
        shifts = [4*(s-head) for s in refs if s >= head]
        out = {}
        for pat, row in nodes.items():
            for shift in shifts:
                if COUNTS[(pat >> shift) & 15] < 3:
                    merge(out, pat + ((1 if r.positive else 4) << shift), row, self.limit)
        if not out:
            raise ValueError("No feasible assignment")
        return out

    def advance(self, move, reactions=()):
        trial = self._trial(move)
        pending = (*self._pending, trial)
        nodes = self._nodes
        peak, width = self.peak, self.width
        t = self.day + 1
        head = t - len(pending)
        for r in reactions:
            nodes = self._extend(nodes, t, head, r)
            peak = max(peak, len(nodes))
        if len(pending) == self.delay:
            updated = {}
            for pat, row in nodes.items():
                merge(updated, pat >> 4, apply(row, pending[0], pat & 15, False), self.limit)
            nodes, pending = updated, pending[1:]
        dates = [self.horizon] * 4
        for pat, row in nodes.items():
            width = max(width, *(len(pairs) for pairs in row))
            # These worst completions must not become tomorrow's memory.
            for slot in pending:
                row = apply(row, slot, pat & 15, True)
                pat >>= 4
            for j, pairs in enumerate(row):
                dates[j] = min(dates[j], pairs[-1][1])
        if trial is not None:
            bound = list(self.boundary)
            bound[move.context] = trial[1]
            self.boundary = tuple(bound)
        self._pending, self._nodes = pending, nodes
        self.peak, self.width = peak, width
        self.day = t
        self.deadlines = tuple(dates)
        self.flags = tuple(last >= t for last in dates)
        return self.flags
