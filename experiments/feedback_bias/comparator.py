"""R17X passive, prequential statistical controls. Only public actions and reactions are inputs."""
from __future__ import annotations

from math import fsum

KEYS = ("r17x_raw", "r17x_arm", "r17x_day", "r17x_day_all",
        "r17x_nohint", "r17x_gls", "r17x_joint")
DECAY = 2**(-1/14)
FLIP = 1/28
STATES = ((0,0),(0,1),(1,0),(1,1))
EPS = 1e-12
Pair = tuple[int, int]
Cue = tuple[bool, tuple[int, ...], int | None]
Observation = tuple[tuple[Pair, ...], tuple[Cue, ...]]


def _evidence(moves, cues, use_hint=True):
    """For each cue return its sign and assignment masses for (00,01,10,11)."""
    rows = []
    for ok, eligible, hinted in cues:
        if not eligible or (hinted is not None and hinted not in eligible):
            raise ValueError("Invalid visible pointer")
        has_hint = use_hint and hinted is not None
        # Integer mass out of 120 handles 1 through 5 candidates and a possible half vote.
        part = (60 if has_hint else 120)//len(eligible)
        w = [0,0,0,0]
        for i in eligible:
            c,a = moves[i]
            w[2*c+a] += part + (60 if has_hint and i==hinted else 0)
        if sum(w)!=120:
            raise ValueError("Invalid candidate multiplicity")
        rows.append((1 if ok else -1,tuple(x/120 for x in w)))
    return rows


def _stats(rows,c):
    """N, sum of action signs, sum of response signs and their cross product."""
    j = 2*c
    n = fsum(w[j]+w[j+1] for _,w in rows)
    x = fsum(w[j+1]-w[j] for _,w in rows)
    y = fsum(s*(w[j]+w[j+1]) for s,w in rows)
    xy = fsum(s*(w[j+1]-w[j]) for s,w in rows)
    return n,x,y,xy


def _within(stats, penalty=0):
    n,x,y,xy = stats
    return xy - x*y/(n+penalty) if n else 0.


def _arm(stats):
    n,x,y,xy = stats
    if n-abs(x)<=EPS:
        return 0.
    # (S1/N1)-(S0/N0), using the sufficient statistics.
    return (y+xy)/(n+x) - (y-xy)/(n-x)


def _condition(rows, state):
    """Conditional-logit probability of the observed positive subset given its size."""
    m = sum(sign==1 for sign,_ in rows)
    if m==0 or m==len(rows):
        return 1.
    # Coefficient of z**m in product_j (1 + odds_j*z). No enumeration of action subsets.
    coef = [1.] + [0.]*m
    actual = 1.
    for sign,w in rows:
        match = (2*state[0]-1)*(w[1]-w[0]) + (2*state[1]-1)*(w[3]-w[2])
        odds = 2**match
        if sign==1:
            actual *= odds
        for k in range(m,0,-1):
            coef[k] += odds * coef[k-1]
    return actual/coef[m]


def _next(prior,rows):
    p = [v*_condition(rows,h) for v,h in zip(prior,STATES)]
    total = fsum(p)
    def transition(a,b):
        d = (a[0]!=b[0]) + (a[1]!=b[1])
        return FLIP**d * (1-FLIP)**(2-d)
    return [fsum(v*transition(a,b) for v,a in zip(p,STATES))/total for b in STATES]


def predict(observed: tuple[Observation, ...]) -> dict[str, list[Pair]]:
    """Emit both context decisions from strictly previous days. Fresh state on every call."""
    output = {name:[] for name in KEYS}
    pooled = [(0.,0.,0.,0.)]*2
    daily = [0.,0.]
    lifetime = [0.,0.]
    uniform = [0.,0.]
    partial = [0.,0.]
    prior = [.25]*4
    for observation in observed:
        scores = (tuple(s[3] for s in pooled), tuple(_arm(s) for s in pooled),
                  daily, lifetime, uniform, partial,
                  tuple(fsum(v for v,h in zip(prior,STATES) if h[c]==1)-.5 for c in (0,1)))
        for name, values in zip(KEYS,scores,strict=True):
            output[name].append((int(values[0]>EPS),int(values[1]>EPS)))
        moves,cues = observation
        rows = _evidence(moves,cues)
        no_hint = _evidence(moves,cues,False)
        for c in (0,1):
            now = _stats(rows,c)
            pooled[c] = tuple(DECAY*v+w for v,w in zip(pooled[c],now))
            daily[c] = DECAY*daily[c] + _within(now)
            lifetime[c] += _within(now)
            uniform[c] = DECAY*uniform[c] + _within(_stats(no_hint,c))
            partial[c] = DECAY*partial[c] + _within(now,1.)
        prior = _next(prior,rows)
    return output
