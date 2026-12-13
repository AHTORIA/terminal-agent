"""Threshold-only audit for synthetic R24 histories. No world or policy imports.

A flag means every legal attribution has crossed this fixed historical boundary
at least once, possibly at different source times. It is not an e-value, a
current-effect estimate, or permission to intervene. See research/R24_CHECK.md.
"""
from __future__ import annotations

from fractions import Fraction
from math import inf, isfinite, nextafter


# A byte stores an index into all (seen, positive) pairs of capacity three.
_PAIRS = tuple((n, k) for n in range(4) for k in range(n + 1))
_NEXT = tuple(tuple(bytes([_PAIRS.index((n + 1, k + sign))]) for sign in (0, 1))
              if n < 3 else None for n, k in _PAIRS)
_START = (1., 1., 1., 1.)


def _floor(x: Fraction) -> float:
    """Round a nonnegative exact factor down if nearest binary64 rounds up."""
    value = float(x)
    return nextafter(value, 0.) if value > x else value


def _steps(p, a, stake, delta):
    # Construct factors just once for a randomized exposure. A deterministic
    # source still consumes reaction capacity, but never changes the wealth.
    if p in (0, 1):
        return None
    p = Fraction(p)
    h = stake * (a - p) / max(p, 1 - p)
    denom = 1 + stake * min(p, 1 - p) * delta

    def pair(lo, hi):
        first, second = h * lo, h * hi
        return (_floor((1 - max(first, second)) / denom),
                _floor((1 + min(first, second)) / denom))

    closed, pending = [], []
    for n, k in _PAIRS:
        q = Fraction(2*k - n, n) if n else Fraction(0)
        closed.append(pair(q, q))
        # Fill every remaining slot with either all negatives or all positives.
        pending.append(pair(Fraction(2*k - 3, 3), Fraction(3 - 2*(n-k), 3)))
    return tuple(closed), tuple(pending)


def _merge(table, pattern, row, limit):
    old = table.get(pattern)
    if old is None:
        if len(table) >= limit:
            raise OverflowError("Exact prefix audit exceeded its state budget")
        table[pattern] = row
    else:
        table[pattern] = tuple(min(x, y) for x, y in zip(old, row))


def _update(row, move, code, pending, threshold):
    offset, tables = move
    if tables is None:
        return row
    out = list(row)
    for j, factor in enumerate(tables[pending][code], offset):
        if out[j] == inf:
            continue
        # Never round evidence upwards. An exact zero stays zero.
        v = nextafter(out[j] * factor, 0.)
        out[j] = inf if v > threshold else v
    return tuple(out)


class Prefix:
    """Maintain the cheapest never-crossed path per state, context and direction.

    Infinite cost means all histories reaching this state have already crossed.
    Reachability is tracked separately by keeping even all-infinite rows, so an
    impossible observation is an input error and never counts as a certificate.
    """
    def __init__(self, *, delay=6, stake=.60, threshold=80. + 1e-9, delta=0.,
                 limit=200_000, include_pending=True):
        if (type(delay) is not int or not 1 <= delay <= 12 or not 0 < stake < 1
                or not 0 <= delta <= 2 or not isfinite(threshold) or threshold <= 1
                or type(limit) is not int or limit < 1 or type(include_pending) is not bool):
            raise ValueError("Invalid prefix audit specification")
        self._delay = delay
        self._stake = Fraction(stake)
        self._delta = Fraction(delta)
        self._threshold = threshold
        self._limit = limit
        self._pending = include_pending
        self._nodes = {b"": _START}
        self._active = ()
        self.day = 0
        self.peak = 1
        self.crossings = (False,) * 4

    @property
    def states(self) -> int:
        return len(self._nodes)

    def advance(self, exposure, reactions=()) -> tuple[bool, bool, bool, bool]:
        t = self.day + 1
        p, a, c = exposure.probability, exposure.action, exposure.context
        if (type(exposure.day) is not int or exposure.day != self.day
                or type(c) is not int or c not in (0, 1) or type(a) is not int or a not in (0, 1)
                or type(p) not in (int, float) or not 0 <= p <= 1
                or type(exposure.permitted) is not bool
                or 0 < p < 1 and not exposure.permitted or p in (0, 1) and p != a):
            raise ValueError("Nonchronological, invalid or unauthorized exposure")
        active = (*self._active, (2*c, _steps(p, a, self._stake, self._delta)))
        head = t - len(active)
        nodes = {key + b"\0": row for key, row in self._nodes.items()}
        peak = self.peak
        for event in reactions:
            refs = event.sources
            if (type(event.positive) is not bool or not isinstance(refs, tuple) or not refs
                    or any(type(x) is not int or not 0 <= x < t for x in refs)
                    or tuple(sorted(set(refs))) != refs or event.hint is not None
                    and (type(event.hint) is not int or event.hint not in refs)):
                raise ValueError("Invalid feedback")
            candidates = [s - head for s in refs if s >= head]
            out = {}
            for pattern, row in nodes.items():
                for i in candidates:
                    steps = _NEXT[pattern[i]]
                    if steps:
                        key = pattern[:i] + steps[event.positive] + pattern[i+1:]
                        _merge(out, key, row, self._limit)
            if not out:
                raise ValueError("No legal attribution within capacity and delay")
            nodes = out
            peak = max(peak, len(nodes))
        if len(active) == self._delay:
            out = {}
            for key, row in nodes.items():
                closed = _update(row, active[0], key[0], False, self._threshold)
                _merge(out, key[1:], closed, self._limit)
            nodes, active = out, active[1:]

        # Pending completions are for this snapshot only. Never multiply them
        # into tomorrow's state. Every completion is no smaller factor by factor.
        flags = [True] * 4
        for key, row in nodes.items():
            if self._pending:
                for move, code in zip(active, key, strict=True):
                    row = _update(row, move, code, True, self._threshold)
            for i, wealth in enumerate(row):
                if wealth != inf:
                    flags[i] = False
            if not any(flags):
                break
        self._nodes, self._active = nodes, active
        self.day, self.peak = t, peak
        self.crossings = tuple(old or new for old, new in zip(self.crossings, flags))
        return self.crossings
