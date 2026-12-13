"""Finite action transitions with reversible, evidence-local updates.

The table stores consequences of approved observations for one finite action family.
Raw wording, user permissions, source identities and the right to mention past events
remain in the evidence store. Never use a synthetic probe as stored fact.
"""
from __future__ import annotations

from math import isfinite
from typing import Iterable, Sequence

Map = tuple[int, ...]


def compose(left: Map, right: Map) -> Map:
    """Apply the chronologically earlier map first."""
    if len(left) != len(right):
        raise ValueError("Mixed action alphabets")
    return tuple(right[i] for i in left)


def unanimous(increments: Sequence[Sequence[float]], threshold: float = 0.) -> tuple[int | None, float]:
    """A winner must dominate every alternative by a positive gap in every reference.

    Return the winning index (None if the threshold fails), and the worst gap of
    the shared winner, or zero when a consistent strict ranking at the top is absent.
    """
    if not increments or len(increments[0]) < 2 or not isfinite(threshold) or threshold < 0:
        raise ValueError("Need a finite nonnegative threshold and at least two actions")
    n = len(increments[0])
    candidate = max(range(n), key=increments[0].__getitem__)
    gap = float("inf")
    for row in increments:
        if len(row) != n or not all(isfinite(x) for x in row):
            raise ValueError("Invalid increment panel")
        runner_up = max(v for i, v in enumerate(row) if i != candidate)
        gap = min(gap, row[candidate] - runner_up)
    if not isfinite(gap):
        raise ValueError("Nonfinite gap")
    return (candidate if gap > threshold else None, max(gap, 0.))


def update_map(increments: Sequence[Sequence[float]], threshold: float = 0.) -> Map:
    action, _ = unanimous(increments, threshold)
    n = len(increments[0])
    return (action,) * n if action is not None else tuple(range(n))


class ActionTimeline:
    """One ordered, local snapshot of a finite action family.

    A revoked leaf becomes identity and has no source material in this tree.
    Callers must separately delete the source and any persisted projections.
    A suffix identifies where prior action ceases to matter, not what natural
    language text is safe or necessary to disclose.
    """
    def __init__(self, actions: int, events: Iterable[Map] = ()):
        if type(actions) is not int or actions < 2:
            raise ValueError("Need two or more actions")
        self.identity = tuple(range(actions))
        values = [self._check(value) for value in events]
        self.size = len(values)
        self.width = 1 << max(0, self.size - 1).bit_length()
        self._tree = [self.identity] * (self.width * 2)
        self._tree[self.width:self.width+self.size] = values
        for i in range(self.width - 1, 0, -1):
            self._combine(i)

    def _check(self, value: Map) -> Map:
        k = len(self.identity)
        if len(value) != k or any(type(i) is not int or i < 0 or i >= k for i in value):
            raise ValueError("Invalid transition")
        return tuple(value)

    def _combine(self, i: int) -> None:
        self._tree[i] = compose(self._tree[2*i], self._tree[2*i+1])

    def replace(self, index: int, value: Map) -> None:
        if type(index) is not int or not 0 <= index < self.size:
            raise IndexError(index)
        i = index + self.width
        self._tree[i] = self._check(value)
        while i > 1:
            i //= 2
            self._combine(i)

    def revoke(self, index: int) -> None:
        self.replace(index, self.identity)

    @property
    def table(self) -> Map:
        """Entry j is the final action when the initial action was j."""
        return self._tree[1]

    def groups(self) -> dict[int, tuple[int, ...]]:
        result: dict[int, list[int]] = {}
        for i, final in enumerate(self.table):
            result.setdefault(final, []).append(i)
        return {j: tuple(members) for j, members in result.items()}

    def independent_suffix(self) -> int | None:
        """Largest starting index such that its suffix maps every initial action to one value."""
        if len(set(self.table)) != 1:
            return None
        i, after = 1, self.identity
        while i < self.width:
            right = i * 2 + 1
            included = compose(self._tree[right], after)
            if len(set(included)) == 1:
                i = right
            else:
                i, after = i * 2, included
        return i - self.width
