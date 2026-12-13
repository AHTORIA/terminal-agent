"""Budgeted selection on a path of authorized, chronological sources.

The caller must establish user scope, dates, permission and role before constructing
edges. Foils are never returned to an answer model. Experimental, no neural dependency.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping
import math


@dataclass(frozen=True)
class Factorial:
    observed: float
    left_replaced: float
    right_replaced: float
    both_replaced: float

    @property
    def interaction(self) -> float:
        return self.observed - self.left_replaced - self.right_replaced + self.both_replaced

    def bonus(self) -> float:
        """Require each real endpoint to improve on its own matched substitution."""
        return max(0., min(self.observed - self.left_replaced,
                           self.observed - self.right_replaced, self.interaction))


def select(unary: Mapping[int, float], bonus: Mapping[int, float], k: int) -> tuple[int, ...]:
    """Exact maximum over singleton/adjacent tiles, at most one bonus per position.

    Each key j of bonus represents (j, j+1). Missing edges are forbidden. The
    returned indices are chronological. The exact budget is min(k, n). Ties
    prefer earlier singletons before pairs, so zero bonus recovers top-k.
    """
    if k < 0 or any(i < 0 or not isinstance(i, int) or not math.isfinite(w) for i, w in unary.items()):
        raise ValueError("Invalid budget or source utility")
    if any(i not in unary or i + 1 not in unary or not math.isfinite(w) or w < 0
           for i, w in bonus.items()):
        raise ValueError("An edge must connect two neighboring, present sources with nonnegative weight")
    items = sorted(unary)
    n, cap = len(items), min(k, len(items))
    if not cap:
        return ()
    table = [[-math.inf] * (cap + 1) for _ in range(n + 1)]
    back = [bytearray(cap + 1) for _ in range(n + 1)]
    for row in table:
        row[0] = 0.
    for length, i in enumerate(items, start=1):
        for budget in range(1, min(cap, length) + 1):
            value = table[length - 1][budget]
            one = table[length - 1][budget - 1] + unary[i]
            if one > value:
                value = one
                back[length][budget] = 1
            if budget >= 2 and bonus.get(i - 1, 0.) > 0:
                both = table[length - 2][budget - 2] + unary[i - 1] + unary[i] + bonus[i - 1]
                if both > value:
                    value = both
                    back[length][budget] = 2
            table[length][budget] = value
    chosen = []
    length, budget = n, cap
    while budget:
        take = back[length][budget]
        if take:
            chosen.extend(items[length - take:length])
            budget -= take
        length -= max(1, take)
    return tuple(sorted(chosen))
