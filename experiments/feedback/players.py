"""Policies consume only the ordered visible sequence. No truth inputs."""
from __future__ import annotations

from dataclasses import dataclass
from math import log
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples/emotional-companion"))
sys.path.insert(0, str(ROOT / "experiments"))
from core.credit import Block, Cue, Filter, Link, Model, TOL
from procedure_b5 import DerivativeGate, IntegralGate

THRESHOLDS = tuple(range(0, 81, 2))


def evidence(moves, cues, assign="soft", *, accuracy=.76, outside=.24):
    """Use visible links only. Potential = observation probability / 0.5."""
    result = []
    for yes, eligible, hint in cues:
        if not eligible:
            continue
        if type(yes) is not bool or hint is not None and hint not in eligible:
            raise ValueError("Bad feedback")
        if (eligible != tuple(sorted(set(eligible))) or min(eligible) < 0
                or max(eligible) >= len(moves)):
            raise ValueError("Malformed candidates")
        sources = eligible
        if assign in ("latest", "hint"):
            sources = (hint if assign == "hint" and hint is not None else eligible[-1],)
        elif assign != "soft":
            raise ValueError(assign)
        weights = [(6 if hint == i else 1) * (.78 ** (eligible[-1] - i)) for i in sources]
        scale = (1. - outside) / sum(weights)
        links = []
        for i, w in zip(sources, weights):
            _, a = moves[i]
            preferred = a ^ int(not yes)
            f = tuple(2 * (accuracy if option == preferred else 1 - accuracy) for option in (0, 1))
            links.append(Link(i, w * scale, f, f[::-1]))
        result.append(Cue(outside, tuple(links)))
    return Block(tuple(c for c, _ in moves), tuple(result))


def mode(values, old):
    if abs(values) < TOL:
        return old
    return int(values > 0)


def margins(f, context, kind):
    """Share the same exact sweep between variants of the binary rule."""
    p = f.forecast(context)
    diff = p[1] - p[0]
    lo = dict.fromkeys(("cue", "day", "delete", "repair"), diff)
    hi = lo.copy()
    for alt in f.alternatives(context, kind):
        z = alt.probabilities[1] - alt.probabilities[0]
        applicable = (("repair",) if alt.variant > 0 else
                      ("cue" if alt.cue >= 0 else "day", "delete", "repair"))
        for key in applicable:
            lo[key] = min(lo[key], z)
            hi[key] = max(hi[key], z)
    return diff, lo, hi


def switch(old, low, high):
    return int(low > TOL) if old == 0 else int(high >= -TOL)


@dataclass(frozen=True)
class Arm:
    code: str
    assign: str = "soft"
    exclusive: bool = True
    shared: float = .5
    hazards: tuple = (.02, .20)
    accuracy: float = .76
    outside: float = .24
    guard: str = "point"


ARMS = (
    Arm("joint", guard="repair"),
    Arm("independent", exclusive=False, guard="delete"),
    Arm("latest", assign="latest", exclusive=False),
    Arm("hint", assign="hint", exclusive=False),
    Arm("global", shared=1.),
    Arm("separate", shared=0.),
    Arm("slow", hazards=(.02,)),
    Arm("fast", hazards=(.20,)),
    Arm("static", hazards=(0.,)),
    Arm("low", accuracy=.62),
    Arm("high", accuracy=.90),
    Arm("no_null", outside=.00001),
)


def bayes(observed, arm, thresholds=THRESHOLDS):
    f = Filter(Model(hazards=arm.hazards, shared=arm.shared, exclusive=arm.exclusive,
                     repairs=arm.guard == "repair"))
    names = [arm.code]
    if arm.guard != "point":
        names.extend(arm.code + "_" + k for k in ("delete", "cue", "day"))
    if arm.guard == "repair":
        names.append(arm.code + "_repair")
    if arm.code == "joint":
        names.extend(f"point{t:02}" for t in thresholds)
    out = {name: [] for name in names}
    current = {name: [0, 0] for name in names}
    for moves, cues in observed:
        for name in names:
            out[name].append(tuple(current[name]))
        f.add(evidence(moves, cues, arm.assign, accuracy=arm.accuracy, outside=arm.outside))
        for ctx in (0, 1):
            d, lo, hi = margins(f, ctx, arm.guard)
            current[arm.code][ctx] = mode(d, current[arm.code][ctx])
            if arm.guard != "point":
                for k in lo:
                    name = arm.code + "_" + k
                    if name in current:
                        current[name][ctx] = switch(current[name][ctx], lo[k], hi[k])
            if arm.code == "joint":
                for t in thresholds:
                    action = current[f"point{t:02}"]
                    if abs(d) > t / 100 + TOL:
                        action[ctx] = int(d > 0)
    return out


def direct(observed):
    """Strong recency, corrected CUSUM and PID comparisons.

    For all observed approval/rejection methods the hint wins over recency.
    Counterfactual error is a *binary* label inferred from the same response.
    It is an assumption, not evidence about an unobserved action.
    """
    names = ("none", "per_cue", "batch4", "majority", "two", "ema", "cusum", "logged_I",
             "inferred_I", "inferred_D", "per_day", "pooled", "context_decay", "soft_vote")
    forecast = {key: [] for key in names}
    current = {key: [0, 0] for key in names}
    previous = [0, 0]
    gates = {k: [cls(budget=10000) for _ in range(2)]
             for k, cls in (("logged_I", IntegralGate), ("inferred_I", IntegralGate),
                            ("inferred_D", DerivativeGate))}
    events = [[], []]
    statistics = {name: [0., 0.] for name in ("cusum", "context_decay", "soft_vote")}
    for t, (moves, cues) in enumerate(observed):
        for k in names:
            forecast[k].append(tuple(current[k]))
        for key in ("context_decay", "soft_vote"):
            statistics[key] = [p * 2 ** (-1/6) for p in statistics[key]]
        for cue in evidence(moves, cues).cues:
            for edge in cue.links:
                c, _ = moves[edge.source]
                statistics["soft_vote"][c] += edge.weight * (edge.factors[1] - edge.factors[0])
        for yes, eligible, hint in cues:
            if not eligible:
                continue
            c, a = moves[hint if hint is not None else eligible[-1]]
            label = a ^ int(not yes)
            events[c].append((t, label))
            current["per_cue"][c] = label
            if len(events[c]) > 1 and events[c][-2][1] == label:
                current["two"][c] = label
            statistics["context_decay"][c] += 2 * label - 1
            estimate = sum((2 * l - 1) * .7 ** k
                           for k, (_, l) in enumerate(reversed(events[c][-8:])))
            current["ema"][c] = mode(estimate, current["ema"][c])
            surprise = log(.6/.1) if label != current["cusum"][c] else log(.4/.9)
            statistics["cusum"][c] = max(0., statistics["cusum"][c] + surprise)
            if statistics["cusum"][c] >= log(20):
                current["cusum"][c] = mode(estimate, current["cusum"][c])
                statistics["cusum"][c] = 0.
            for key, pair in gates.items():
                action = a if key == "logged_I" else current[key][c]
                decision = pair[c].observe(str(action), action == label, str(c), str(label))
                if decision.rollback:
                    current[key][c] = previous[c]
                if decision.fire:
                    if key == "inferred_D":
                        previous[c] = current[key][c]
                    current[key][c] = mode(estimate, current[key][c])
        for c in (0, 1):
            for key in ("context_decay", "soft_vote"):
                current[key][c] = mode(statistics[key][c], current[key][c])
            for key, depth in (("per_day", 1), ("batch4", 4), ("majority", t + 1)):
                if (t + 1) % depth == 0:
                    votes = sum(2 * l - 1 for d, l in events[c] if d > t - depth)
                    current[key][c] = mode(votes, current[key][c])
            current["pooled"][c] = mode(sum(statistics["context_decay"]), current["pooled"][c])
    return forecast


def predict(observed, *, arms=ARMS, thresholds=THRESHOLDS):
    forecast = direct(observed)
    for arm in arms:
        forecast.update(bayes(observed, arm, thresholds))
    return forecast
