"""Power allocation across matched and verified evidence, fixed design only.

The matched endpoint can be very weak when the reporting bounds are wide.
Intersecting with a separately calibrated audit-only bound protects this
case. The error split does not require independence between the two scores.
"""
from __future__ import annotations

from math import isfinite
import numpy as np

from .frontier import choose, dominating_mass, invert, lower_score
from experiments.observability_controls.methods import _pick_weights, _law


def _audit(o, direction, cells):
    T = o["query"]
    observed = [[d for d in o["days"] if d["action"] == a and d["verified"] is not None] for a in (0,1)]
    ages = [np.array([T-d["day"] for d in arm]) for arm in observed]
    weights = _pick_weights(ages,o["drift"],T)
    scales = [max(1,int(z.sum())) for z in weights]
    pairs, stat = [], 0
    for a,arm in enumerate(observed):
        signs = np.array([int((x["verified"] == a) == (direction == 1)) for x in arm],dtype=int)
        stat += scales[1-a] * int(weights[a] @ signs)
        pmf = _law(np.arange(cells+1)/cells, ages[a]*o["drift"], weights[a])
        pairs.append((np.arange(pmf.shape[1]) * scales[1-a],pmf))
    return pairs, stat


def combine(o, *, share=.25, grid=128, matching="exact", drift=True, passive_mode="positive"):
    """Allocate share of total alpha to passive + verified, rest to verified only."""
    if not 0 < share <= 1 or grid <= 0 or grid & (grid-1):
        raise ValueError("Invalid grid or significance split")
    # q, assignment and presence of an audit are known before using its answer.
    # If none, every audit-only interval is [-1,1] and receives no error budget.
    if not any(row["verified"] is not None for row in o["days"]):
        share = 1.
    if not drift:
        o = dict(o,drift=0.)
    d = choose(o, passive_mode)
    laws = [dominating_mass(o,d,a,grid) for a in (0,1)]
    ends, aud, mix = [], [], []
    for sign in (1,-1):
        mixed, empty = invert(laws,lower_score(o,d,sign,matching),.05*share)
        if empty:
            return dict(failed=True)
        if share < 1.:
            lookup, threshold = _audit(o,sign,grid)
            clean, empty = invert(lookup, threshold, .05 * (1-share))
            if empty:
                return dict(failed=True)
        else:
            clean = -1.
        ends.append(max(mixed,clean))
        aud.append(clean)
        mix.append(mixed)
    lo, hi = ends[0], -ends[1]
    if not (isfinite(lo+hi) and lo <= hi):
        return dict(failed=True)
    return dict(lo=lo,hi=hi,estimate=(lo+hi)*.5,
                meta=dict(share=share, horizon=d.horizon, sources=[len(z) for z in d.arms],
                          verified=[aud[0],-aud[1]],combined=[mix[0],-mix[1]]))


def select_share(o, scale=1.):
    """Smaller budget to the noisier experiment. This proxy has no role in calibration."""
    v = max(choose(o,"audit").proxy,.001)
    c = max(choose(o,"positive").proxy,.001)
    return max(.05, min(.95, (v*scale)**2 / ((v*scale)**2+c**2)))


def guarded(o):
    return combine(o,share=select_share(o))


def no_capacity(o):
    return combine(o,share=select_share(o), matching="relaxed")


def no_consistency(o):
    return combine(o,share=select_share(o), matching="blind")


def hint(o):
    return combine(o,share=select_share(o), matching="hint")


def stationarity(o):
    return combine(o,share=select_share(o), drift=False)
