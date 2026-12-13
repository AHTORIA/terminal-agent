"""Competing R10 policies. Only the observed user string sequence and rendered actions are visible."""
from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import math
from pathlib import Path
import re

import numpy as np

from event_panels import panels

# The same operator used by the companion. Import the file without importing
# the application package ("core" can also point to the root terminal agent).
CORE = Path(__file__).resolve().parents[2] / "examples/emotional-companion/core/transitions.py"
spec = importlib.util.spec_from_file_location("echo_transition", CORE)
transitions = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transitions)

METHODS = ("neutral", "anchored", "mean", "robust", "raw_neutral", "raw_anchored",
           "raw_unanimous", "strongest", "reverse", "robust_probability")
CONTROLS = ("first", "last_literal", "alphabetical", "constant_second", "all_mentions")


@dataclass(frozen=True)
class Cue:
    # Positive signs point toward action 1. Zero preserves the incoming state.
    neutral: float
    anchored: tuple[float, float]
    mean: float
    robust: float
    raw_neutral: float
    raw_anchored: tuple[float, float]
    raw_unanimous: float
    robust_probability: float


def compatibility(value, use_prob=False):
    entailed, contradicted, neutral = value
    if not use_prob:
        return entailed - contradicted
    peak = max(value)
    a, b, c = (math.exp(x - peak) for x in value)
    return (a-b)/(a+b+c)


def worst(rows):
    winner, gap = transitions.unanimous(rows)
    return gap if winner == 1 else -gap if winner == 0 else 0.


def delta(a):
    return a[1] - a[0]


def encode(values, topic, actions, text):
    raw = [[0., 0.] for _ in range(3)]
    diff = [[0., 0.] for _ in range(3)]
    probability = [[0., 0.] for _ in range(3)]
    for i, j, before, after in panels(topic, actions, text):
        a, b = values[before], values[after]
        raw[i][j] = compatibility(b)
        diff[i][j] = raw[i][j] - compatibility(a)
        probability[i][j] = compatibility(b, True) - compatibility(a, True)
    return Cue(delta(diff[0]), (delta(diff[1]), delta(diff[2])), math.fsum(map(delta, diff))/3,
               worst(diff), delta(raw[0]), (delta(raw[1]), delta(raw[2])), worst(raw), worst(probability))


def literal(text, actions):
    present = [i for i, a in enumerate(actions) if re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", text, re.I)]
    return present[0] if len(present) == 1 else None


def action_inputs(task, signals):
    """Rely on lexical evidence or a neutral reading at intake, never on a target label."""
    sequence = [signals[task.topic, task.actions, text] for text in task.turns]
    explicit = [literal(text, task.actions) for text in task.turns]
    initial = explicit[0] if explicit[0] is not None else int(sequence[0].raw_neutral > 0)
    last = next((x for x in reversed(explicit) if x is not None), initial)
    mentions = [sum(item == i for item in explicit) for i in (0, 1)]
    controls = dict(first=initial, last_literal=last, alphabetical=0, constant_second=1,
                    all_mentions=initial if mentions[0] == mentions[1] else int(mentions[1] > mentions[0]))
    seq = sequence[1:]
    paths = {s: tuple(getattr(c, s) for c in seq)
             for s in ("neutral", "mean", "robust", "raw_neutral", "raw_unanimous", "robust_probability")}
    paths["anchored"] = tuple(c.anchored[initial] for c in seq)
    paths["raw_anchored"] = tuple(c.raw_anchored[initial] for c in seq)
    paths["strongest"] = (max(paths["neutral"][::-1], key=abs),)
    paths["reverse"] = paths["robust"][::-1]
    return controls, paths


def result(initial, scores, threshold):
    # Exact reduction of the binary transition tree: only the final active assignment matters.
    for v in reversed(scores):
        if abs(v) > threshold:
            return int(v > 0)
    return initial


def tree_result(initial, scores, threshold):
    tree = transitions.ActionTimeline(2, (transitions.update_map([[0., v]], threshold) for v in scores))
    return tree.table[initial], tree.independent_suffix()


def frontier(initial, scores):
    """Piecewise-constant answer path for all non-negative thresholds in one pass.

    A later event dominates all earlier events of no greater magnitude. Iterating
    backwards leaves a staircase of strict suffix records. At each boundary the
    event falling out is no longer admissible (strict greater-than test).
    """
    low = 0.
    for v in reversed(scores):
        if not math.isfinite(v):
            raise ValueError("Invalid observation")
        if abs(v) > low:
            yield low, abs(v), int(v > 0)
            low = abs(v)
    yield low, None, initial


def fit(initial, scores, gold, no_event):
    """Exact threshold selection on the balanced, fully observed development set.

    Computes counts on half-open intervals with a difference array, avoiding an
    exhaustive grid of row replays. Equal condition sizes make the objective macro.
    """
    n = len(gold)
    if not (n and len(initial) == len(scores) == len(no_event) == n and sum(no_event)):
        raise ValueError("Missing development data")
    thresholds = sorted(set([0.] + [abs(x) for path in scores for x in path]))
    index = {v: i for i, v in enumerate(thresholds)}
    counts = np.zeros((len(index) + 1, 2), dtype=np.int64)
    for prior, seq, answer, stable in zip(initial, scores, gold, no_event, strict=True):
        for low, high, action in frontier(prior, seq):
            a, b = index[low], index[high] if high is not None else len(index)
            for j, measure in enumerate((int(answer == action), int(stable and action != prior))):
                counts[a, j] += measure
                counts[b, j] -= measure
    total = np.cumsum(counts[:-1], axis=0)
    # Include a large enough threshold to disable all updates.
    if total[-1, 1] or total[-1, 0] != sum(x == y for x, y in zip(initial, gold, strict=True)):
        raise ValueError("Threshold staircase mismatch")
    valid = 20*total[:, 1] <= sum(no_event)
    def select(mask):
        eligible = np.flatnonzero(mask)
        best = max(eligible.tolist(), key=lambda i: (int(total[i, 0]), thresholds[i]))
        return dict(tau=thresholds[best], correct=int(total[best, 0]), flips=int(total[best, 1]))
    return dict(constrained=select(valid), free=select(np.ones_like(valid)),
                zero=dict(tau=0., correct=int(total[0, 0]), flips=int(total[0, 1])),
                breakpoints=len(thresholds))
