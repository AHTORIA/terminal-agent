"""Independent R24 developer controls. These policies only import the public API."""
from __future__ import annotations

from collections import defaultdict
from math import sqrt

from .api import MAX_DELAY, Choice, View


def first():
    """Obey the current constraint, otherwise listen. Never assert a preference."""
    def policy(view: View) -> Choice:
        return Choice(view.allowed[0])
    return policy


def early_trial():
    """Use every authorized opportunity until the cap. The schedule ignores signs."""
    def policy(view: View) -> Choice:
        if view.can_randomize:
            return Choice(0.5, True)
        return Choice(view.allowed[0])
    return policy


def _recommend(view: View, score: float, count: float, randomized: bool = False) -> Choice:
    if len(view.allowed) == 1:
        return Choice(view.allowed[0])
    direction = int(score > 0)
    # Descriptive threshold, not a p-value or a confidence sequence.
    claim = direction if count >= 6 and abs(score) > sqrt(count) else None
    return Choice(0.5 if randomized else direction, randomized, claim)


def votes():
    """Naive unadjusted attribution to every candidate including constrained days."""
    scores = [0.0, 0.0]
    weights = [0.0, 0.0]

    def policy(view: View) -> Choice:
        for r in view.arrivals:
            w = 1 / len(r.sources)
            for source in r.sources:
                move = view.history[source]
                scores[move.context] += w if move.action == int(r.sign) else -w
                weights[move.context] += w
        c = view.context
        return _recommend(view, scores[c], weights[c])
    return policy


def spaced():
    """First authorized trial of each six-day block, up to the ordinary cap.

    Use at most one bounded score per mature randomized source. Ambiguous
    attributions are discarded. Selection and missingness can still bias this.
    """
    signs = defaultdict(list)
    scores = [0.0, 0.0]
    counts = [0, 0]
    previous = -1

    def policy(view: View) -> Choice:
        nonlocal previous
        for r in view.arrivals:
            if len(r.sources) == 1:
                source = r.sources[0]
                if view.history[source].explore:
                    signs[source].append(1 if r.sign else -1)
        mature = view.day - MAX_DELAY
        if outcomes := signs.pop(mature, []):
            move = view.history[mature]
            scores[move.context] += (2 * move.action - 1) * sum(outcomes) / len(outcomes)
            counts[move.context] += 1
        block = view.day // MAX_DELAY
        trial = view.can_randomize and block != previous
        if trial:
            previous = block
        c = view.context
        return _recommend(view, scores[c], counts[c], trial)
    return policy

