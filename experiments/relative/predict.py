"""R17 filters. Only the history before the evaluation day is consumed."""
from __future__ import annotations

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/"feedback"), str(HERE.parent)]
from players import Model, direct, evidence, mode
from core.relative import RelativeFilter


def relative(observed, *, exclusive=True, shared=.5, assign="soft", hazards=(.02,.2),
             accuracy=.76, outside=.24):
    tracker = RelativeFilter(Model(exclusive=exclusive, shared=shared, hazards=hazards))
    names = {"G": 0., "half": .5, "H": 1., "mix": None}
    choices = {k: [] for k in names}
    for moves, cues in observed:
        for name, rate in names.items():
            old = choices[name][-1] if choices[name] else (0, 0)
            choices[name].append(tuple(mode(tracker.forecast(c,rate=rate)[1]-.5,old[c]) for c in (0,1)))
        block = evidence(moves, cues, assign, accuracy=accuracy, outside=outside)
        tracker.add(block, tuple(y for y,candidates,_ in cues if candidates))
    return choices, tracker


def centered(observed):
    """Within-day demeaned responses for each supported action, no latent state."""
    acc = [0., 0.]
    history = []
    for moves, cues in observed:
        old = history[-1] if history else (0,0)
        history.append(tuple(mode(score,action) for score,action in zip(acc,old)))
        acc = [p * 2 ** (-1/6) for p in acc]
        b = evidence(moves, cues)
        y = [2*int(yes) - 1 for yes,sources,_ in cues if sources]
        if not y:
            continue
        avg = sum(y) / len(y)
        for response,row in zip(y,b.cues):
            for edge in row.links:
                ctx, a = moves[edge.source]
                acc[ctx] += edge.weight * (2*a-1) * (response-avg)
    return history


VARIANTS = {
    "independent": dict(exclusive=False),
    "hint": dict(exclusive=False, assign="hint"),
    "global": dict(shared=1.),
    "separate": dict(shared=0.),
    "slow": dict(hazards=(.02,)),
    "strong": dict(accuracy=.90),
    "weak": dict(accuracy=.62),
    "no_null": dict(outside=.00001),
}


def predict(observed):
    # The external comparators are maintained by a separate author.
    from feedback_bias.comparator import predict as external
    current, tracker = relative(observed)
    for suffix, kwargs in VARIANTS.items():
        other, _ = relative(observed, **kwargs)
        current.update({k+"_"+suffix:v for k,v in other.items() if k != "half"})
    other = direct(observed)
    current.update(other)
    current["centered"] = centered(observed)
    external_predictions = external(observed)
    if not external_predictions or not all(k.startswith("r17x_") for k in external_predictions):
        raise ValueError("Expected external controls")
    current.update(external_predictions)
    return current, {"lambda": tracker.weights, "log_e":tracker.log_e, "maximum_log_e":tracker.maximum_log_e}
