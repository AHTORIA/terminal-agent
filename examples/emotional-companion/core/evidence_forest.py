"""Choose a small, possibly empty set of utterances on a directed forest.

Values use integer units. The adversary may erase the positive effect of up
to gamma uncertain links (optionally fractional), never the negative effects.
The robust dynamic program solves this finite scoring model exactly. Its
optimality does not imply that learned or hand-set coefficients are correct.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True, slots=True)
class Link:
    """Payoffs for an earlier parent and its later child, in temporal order."""

    parent: int
    earlier_only: int
    later_only: int
    both: int
    uncertain: int  # maximum loss of joint value when this link is wrong

    def gain(self, earlier: bool, later: bool, cap: int) -> int:
        if earlier and later:
            return self.both - max(0, self.uncertain - cap)
        if earlier:
            return self.earlier_only
        return self.later_only if later else 0


@dataclass(frozen=True, slots=True)
class Witness:
    value: Fraction
    indices: tuple[int, ...]
    threshold: int


def _validate(values, links, limit, gamma, blocked):
    if len(values) != len(links) or any(type(x) is not int for x in values):
        raise ValueError("One integer value and optional incoming link per utterance")
    if type(limit) is not int or limit < 0 or type(gamma) not in (Fraction, int) or gamma < 0:
        raise ValueError("Expected a nonnegative integer count and rational uncertainty")
    if any(type(i) is not int or not 0 <= i < len(values) for i in blocked):
        raise ValueError("An exclusion must refer to an existing utterance")
    for i, edge in enumerate(links):
        if edge is None:
            continue
        if (not isinstance(edge, Link) or any(type(x) is not int for x in (
                edge.parent, edge.earlier_only, edge.later_only, edge.both, edge.uncertain))
                or not 0 <= edge.parent < i or not 0 <= edge.uncertain <= edge.both):
            raise ValueError("Links must point back in time with bounded joint loss")


def _pass(values, links, limit, blocked, cap):
    n = len(values)
    # State of a subtree is (is its root in the selection, cardinality).
    # The extra forbidden vertex n joins the forest without using a slot.
    # Each cell stores (objective, bit set). Maximizing bit sets prioritizes
    # newer evidence in a tie, after minimizing size at the final root.
    dp = [{(0, 0): (0, 0)} for _ in range(n + 1)]
    for i, v in enumerate(values):
        if i not in blocked and limit:
            dp[i][1, 1] = (v, 1 << i)
    for i in range(n - 1, -1, -1):
        edge = links[i]
        parent = n if edge is None else edge.parent
        merged = {}
        for (take, count), (value, mask) in dp[parent].items():
            for (child, k), (payoff, bits) in dp[i].items():
                if count + k > limit:
                    continue
                gain = edge.gain(take, child, cap) if edge else 0
                key = take, count + k
                item = (value + payoff + gain, mask | bits)
                if key not in merged or item > merged[key]:
                    merged[key] = item
        dp[parent] = merged
        dp[i] = None
    return max((v, -k, bits) for (_, k), (v, bits) in dp[n].items())


def optimize(values: list[int], links: list[Link | None], limit: int, *,
             gamma: int | Fraction = 0, blocked=frozenset()) -> Witness:
    """Zero disclosure is always feasible. No substring or half message is emitted."""
    blocked = frozenset(blocked)
    _validate(values, links, limit, gamma, blocked)
    losses = {e.uncertain for e in links if e}
    if not gamma:
        grid = (max(losses, default=0),)
    elif gamma >= limit - 1:
        grid = (0,)  # a forest induced by k selected vertices has at most k-1 links
    else:
        grid = sorted({0, *losses})
    best = None
    for cap in grid:
        v, minus_k, bits = _pass(values, links, limit, blocked, cap)
        item = (Fraction(v - gamma * cap), minus_k, bits, -cap)
        if best is None or item > best:
            best = item
    value, _, bits, neg_threshold = best
    return Witness(value, tuple(i for i in range(len(values)) if bits & (1 << i)), -neg_threshold)


def score(values, links, selected, *, gamma=0):
    """Direct primal evaluation, independent of the dynamic program and its dual grid."""
    chosen = set(selected)
    total = sum(values[i] for i in chosen)
    losses = []
    for i, edge in enumerate(links):
        if not edge:
            continue
        if i in chosen and edge.parent in chosen:
            total += edge.both
            losses.append(edge.uncertain)
        elif i in chosen:
            total += edge.later_only
        elif edge.parent in chosen:
            total += edge.earlier_only
    remaining = Fraction(gamma)
    for drop in sorted(losses, reverse=True):
        if not remaining:
            break
        spend = min(1, remaining)
        total -= spend * drop
        remaining -= spend
    return Fraction(total)
