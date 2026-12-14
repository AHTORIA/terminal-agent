"""Research only: a contamination decision rule with a design-specific support.

Choose endpoint uncertainty separately from the amount of contamination.
Only the latter is tuned on development. The auxiliary identification
construction does not certify probability of the ambiguity model.
"""
from __future__ import annotations
import numpy as np
from . import ambiguity
from experiments.observability_controls.methods import _posterior


def packet(o):
    result=ambiguity.recent(o)
    separate=ambiguity.certify(o)
    return dict(random=float(result.random_design),separate=float(separate.conditional),
                paired=float(max(result.conditional,separate.conditional)))


def posterior(o, shape=8.):
    # Same grid and RNG as linkbayes. Fit independently in every method call.
    mass=_posterior(o,shape=shape)
    n=(1+len(mass))//2
    values=np.arange(1-n,n)/n
    return values,mass


def minimax(values,mass,B,eps):
    """Exact optimization for the finite posterior and uniform IS penalty.

    Fix a cap d on distance from either witness endpoint to the interval.
    The constrained Bayes act clips two quantiles. The remaining objective
    is piecewise affine in d with known breakpoints, including ties.
    """
    if not (0<=eps<.5 and 0<=B<=1 and len(mass)==len(values)):
        raise ValueError("bad contamination model")
    values=np.asarray(values,dtype=float)
    mass=np.asarray(mass,dtype=float)
    if not (np.all(np.diff(values)>0) and np.all(mass>=0) and abs(mass.sum()-1)<1e-10
            and min(values)>=-1. and max(values)<=1.):
        raise ValueError("bad posterior")
    cdf=np.cumsum(mass)
    q=.05/(1.-eps)
    a,b=values[np.searchsorted(cdf,[q,1.-q])]
    d=np.unique(np.clip(np.r_[0.,1+B,B-values,B+values],0.,1+B))
    lo=np.minimum(a,d-B)
    hi=np.maximum(b,B-d)
    loss=(hi-lo)+20.*((1-eps)*(
        (np.maximum(0.,lo[:,None]-values)+np.maximum(0.,values-hi[:,None]))@mass)
        +eps*np.maximum(np.maximum(lo+B,B-hi),0.))
    # Smallest cap at a numerical tie. The point decision uses absolute loss.
    pos=np.flatnonzero(loss<=loss.min()+1e-13)[0]
    pts=np.unique(np.r_[values,0.])
    risk=(1-eps)*(np.abs(pts[:,None]-values)@mass)+eps*(B+np.abs(pts))
    ok=pts[risk<=risk.min()+1e-13]
    return float(lo[pos]),float(hi[pos]),float(ok[np.argmin(np.abs(ok))])


def input_summary(o,shape=8.):
    values,mass=posterior(o,shape)
    return dict(meta=dict(values=values.tolist(),mass=mass.tolist(),**packet(o)),
                lo=-1.,hi=1.,estimate=0.)


def predict(info,*,eps=.04,source="paired",factor=1.,expansion="center",inertia=0.):
    """Optional scaling after the minimax optimization. No conditional coverage claim."""
    x,p=np.asarray(info["values"]),np.asarray(info["mass"])
    B=info[source] if source!="full" else 1.
    lo,hi,point=minimax(x,p,B,eps)
    center=.5*(lo+hi)
    radius=.5*(hi-lo)
    if expansion=="zero":
        center=0.
    elif expansion=="point":
        center=point
    elif expansion!="center":
        raise ValueError(expansion)
    if inertia:
        shrink=1./(1.+inertia*B*B)
        center*=shrink
        point*=shrink
    return dict(lo=float(max(-1.,center-radius*factor)),hi=float(min(1.,center+radius*factor)),
                estimate=float(point),meta=dict(B=B,raw_center=center,raw_radius=radius))


def act(o, *, shape=8., **opts):
    return predict(input_summary(o,shape)["meta"],**opts)
