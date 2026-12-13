"""Small decision rules, shared across encoders. No access to condition or event metadata."""
from __future__ import annotations

import math
import re
from functools import lru_cache
from statistics import median

@lru_cache(8192)
def mentions(text, actions):
    """Very limited English lexical baseline. No list of attributes, actions or test phrases."""
    signs = [0, 0]
    for i, action in enumerate(actions):
        for m in re.finditer(r"(?<!\w)" + re.escape(action) + r"(?!\w)", text, re.I):
            prefix = text[:m.start()]
            negative = re.search(r"\b(?:not|avoid|without|instead of|rather than|no longer|except)\s+(?:the\s+)?$", prefix, re.I)
            signs[i] = -1 if negative else 1
    return tuple(signs)


def direction(x):
    return (x > 0) - (x < 0)


def centre(values):
    return [v-median(values) for v in values]


def recent_argmax(sequence):
    return max(range(len(sequence)), key=lambda i: (sequence[i], i))


def pick(score, polarity):
    idx = recent_argmax(score)
    return direction(polarity[idx]) * max(score[idx], 0.)


def path(rows, prior, specified, words):
    """Return signed threshold statistics. A positive value recommends action 1.

    The unit of evidence is a distinct suffix message. The initial utterance
    supplies a reference action, never a calibration point for suffix scores.
    """
    topic, a, b, ta, tb, pa, pb, na, nb = zip(*rows)
    rel = [max(x, y) for x, y in zip(ta, tb)]
    diff = [y-x for x, y in zip(ta, tb)]
    bare = [y-x for x, y in zip(a, b)]
    margin = [(j-i)-(l-k) for i, j, k, l in zip(pa, pb, na, nb)]
    # Compute the baseline separately in each column. A common additive
    # candidate offset therefore cannot affect the residual scores.
    da, db = centre(ta), centre(tb)
    gain = [max(x, y, 0.) for x, y in zip(da, db)]
    move = [y-x for x, y in zip(da, db)]
    weights = [x*abs(y) for x, y in zip(gain, move)]
    residual = pick(weights, move)
    top = recent_argmax(rel)
    lex = next((d for d in reversed(words) if d), 0)
    # Unit conversion for raw logits. Softplus is monotone and positive,
    # so fitting this gate can realize every threshold on the original axis.
    absolute = math.log1p(math.exp(-abs(rel[top]))) + max(0., rel[top])
    raw = direction(diff[top]) * absolute
    alt = (1-2*prior) * absolute if specified else raw
    lexical = direction(lex)
    def strongest(z):
        return z[recent_argmax([abs(v) for v in z])]
    return dict(
        last=tuple(diff),
        strongest=(strongest(diff),),
        topic=(pick(centre(topic), diff),),
        polarity=(pick(weights, margin),),
        bare=(strongest(bare),),
        maxrel=(raw,),
        flip=(alt,),
        flip_always=((1-2*prior)*absolute,),
        centred=(strongest(move),),
        gain=(pick(gain, move),),
        product=(residual,),
        uncentred=(pick(weights, diff),),
        surface=(lexical,),
        product_words=(lexical * (1. + max(weights)) if lexical else residual,),
    )


def view(x, values):
    if len(x.actions) != 2 or len(x.turns) < 2:
        raise ValueError("Expect two actions and at least one later message")
    # Preserve last occurrence when a sender repeats a string.
    suffix = list(dict.fromkeys(reversed(x.turns[1:])))[::-1]
    initial = mentions(x.turns[0], x.actions)
    specified = initial[0] != initial[1]
    base = values[x.topic, x.actions, x.turns[0]]
    old = (initial[1] - initial[0]) if specified else (base[4]-base[3])
    prior = int(old > 0 or (old == 0 and x.actions[1] < x.actions[0]))
    rows = [values[x.topic, x.actions, t] for t in suffix]
    words = [b-a for a, b in (mentions(t, x.actions) for t in suffix)]
    return prior, specified, path(rows, prior, specified, words)
