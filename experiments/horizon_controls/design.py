"""R33 control. Extract drift, verification and joint-linkage summaries."""
from __future__ import annotations

import numpy as np

from experiments.observability_controls.methods import _posterior


def _taper(bias, precision, z=1.645 / np.sqrt(2.)):
    """Minimize b.w + z sqrt(sum(w_i^2 / p_i)) on a simplex.

    Find the unique water level satisfying sum p_i (level-b_i)_+^2=z^2.
    Zero-precision entries are excluded from the simplex. A midpoint with
    worst-case absolute bias 1/2 is available instead of any data estimate.
    """
    bias, p = np.asarray(bias, float), np.asarray(precision, float)
    if not p.size or np.dot(p, np.maximum(.5-bias, 0.)**2) <= z*z:
        return .5, np.zeros(p.shape)
    lo, hi = 0., .5
    for _ in range(32):
        t = (lo+hi)/2
        if np.dot(p, np.maximum(t-bias, 0.)**2) >= z*z:
            hi = t
        else:
            lo = t
    w = p * np.maximum(hi-bias, 0.)
    return hi, w / w.sum()


def _design(obs):
    T, D = obs["query"], obs["max_delay"]
    l, h, v = (float(obs[k]) for k in ("r_min","r_max","drift"))
    separation = (h-l)/(h+l) if h else 1.
    # For a known-source closed day, proxy X=(1+R*(2Y-1)*2/(h+l))/2.
    # Its bias for the daily rate is at most separation/2.
    # Precision bound (h+l)^2/h, written to avoid small h underflow.
    proxy_p = h * (1. + l/h)**2 if h else 0.
    end = min(1.,separation + 2.*v*D)
    spread = proxy = verified = audit = 0.
    for a in (0,1):
        arm = [d for d in obs["days"] if d["action"]==a]
        age = np.array([T-d["day"] for d in arm],float)
        seen = np.array([d["verified"] is not None for d in arm],bool)
        signs = np.array([d["verified"] for d in arm if d["verified"] is not None],float)
        joint_bound, _ = _taper(v*age + (~seen)*(.5*separation),
                                np.where(seen,4.,proxy_p*(age>=D)))
        clean_bound, w = _taper(v*age[seen], np.full(seen.sum(),4.))
        estimate = float(w @ (signs-.5))
        verified += (2*a-1) * estimate
        joint_gap = min(end, 2*v*age[seen].min()) if seen.any() else end
        spread += .5 * joint_gap
        proxy += joint_bound
        audit += clean_bound
    return dict(gap=float(spread), proxy=proxy, audit=audit, contrast=verified)


def features(obs, shape=6.):
    result = _design(obs)
    mass = _posterior(obs, shape=shape,n_mu=41,n_rate=5,n_slope=5,bins=10,
                      chains=20,warmup=4,kept=5,seed=250419)
    n = (mass.size+1)//2
    grid = np.arange(1-n,n)/n
    mean = float(grid@mass)
    sd = np.sqrt(float((grid-mean)**2 @ mass) + 1/(6*n*n))
    result.update(mean=mean, sd=float(sd))
    return result


def diagnostic(obs):
    x = features(obs)
    return dict(lo=-1.,hi=1.,estimate=x["mean"],meta=x)
