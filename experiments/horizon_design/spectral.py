"""Design-only scores from Hellinger affinity, followed by finite-sample inversion.

The likelihood kernel is an oracle design heuristic. No source assignment is
assumed correct. Confidence uses worst feasible matching and a separate
product law. See research/R33_METHOD.md for hypotheses, proof and caveats.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from functools import reduce
import numpy as np
from scipy.optimize import linear_sum_assignment

from experiments.partial_feedback.frontier import invert


@dataclass(frozen=True)
class Plan:
    weight: tuple[int, ...]
    levels: tuple[float, float]
    audit_only: bool
    n_verified: int


def visible(o):
    # Reading a verification *indicator* is allowed. The label and every
    # characteristic of the received report list are excluded from design.
    T, D = o["query"], o["max_delay"]
    arm = np.fromiter((r["action"] for r in o["days"]), dtype=int)
    audited = np.fromiter((r["verified"] is not None for r in o["days"]), dtype=bool)
    age = T-np.arange(T)
    if len(arm)!=T or not np.isin(arm,[0,1]).all() or D<1:
        raise ValueError("malformed design")
    return age,arm,audited


def evidence_curve(ages,audit,v,l,h,grid):
    """Loss of affinity for oracle singletons in the symmetric paired family."""
    b = np.maximum(0.,grid[:,None] - ages*v)
    high = (.5+b)*np.where(audit,1.,l)
    low = (.5-b)*np.where(audit,1.,h)
    loss = np.maximum(0.,np.sqrt(high)-np.sqrt(low))**2
    return -np.log1p(-np.minimum(loss,1.-2.**-48)).sum(axis=1)


def allocation(curves, target):
    """Maximize summed grid displacement within a log-affinity budget."""
    first,second=curves
    other=np.searchsorted(second,target-first,side="right")-1
    i=np.arange(len(other))[other>=0]
    j=other[i]
    possible=i+j
    at=possible==possible.max()
    i,j=i[at],j[at]
    # Include the next increment in the tie breaker. Equal design arms yield
    # symmetric real levels when two adjacent solutions are equally good.
    slack=abs(first[i]-second[j])
    at=slack<=slack.min()+1e-12
    return np.array([i[at].mean(),j[at].mean()])


def design(o, *, target=1.35, scale=4, mode="joint", aging=True):
    """Integer approximation to an oracle log ratio. Deterministic, arm-balanced."""
    v,l,h = (float(o[k]) for k in ("drift","r_min","r_max"))
    if not aging:
        v=0.
    if mode not in {"joint","audit","switch","gate","attenuate","positive"} or scale<1 or target<=0:
        raise ValueError("unknown design")
    ages,arm,known=visible(o)
    active=known | (ages>=o["max_delay"])
    if mode=="audit" or (mode=="switch" and known.any() and l<1):
        active=known.copy()
    # Discount the passive channel when the current design allows cross-arm
    # confusion and a verified anchor exists. A working assumption for power,
    # never used to replace the true reporting bounds in inversion.
    discount=np.ones(len(arm))
    if mode in {"gate","attenuate"} and known.any() and l<1.:
        cross = np.zeros(len(arm),bool)
        for k in range(1,o["max_delay"]):
            diff = arm[k:]!=arm[:-k]
            cross[k:] |= diff
            cross[:-k] |= diff
        if mode=="gate":
            active &= known | ~cross
        else:
            discount[~known & cross]=.2
    if not active.any():
        return Plan((0,)*len(arm),(.5,.5),True,int(known.sum()))
    # A regular, explicit grid avoids floating point endpoints with log(0).
    grid=np.arange(512)/1024.
    curves=[]
    for a in (0,1):
        mask=active & (arm==a)
        # The discount here scales both retention bounds in the proxy only.
        curves.append(evidence_curve(ages[mask],known[mask],v,
                                     l*discount[mask],h*discount[mask],grid))
    levels=allocation(curves,target)/1024.
    d=np.maximum(0.,levels[arm] - ages*v)
    high=(.5+d)*np.where(known,1.,l)
    low=(.5-d)*np.where(known,1.,h)
    logratio=np.maximum(0.,np.log(np.maximum(high,1e-200))-np.log(np.maximum(low,1e-200)))
    logratio*=discount
    logratio[~active]=0.
    if logratio.max()<=1e-12:
        # No prior separation. A high realized count can still carry information.
        logratio[active]=1.
    weight=np.maximum(0,np.floor(logratio/logratio.max()*scale+.5)).astype(int)
    # Null arm loss can otherwise force uninformative answers after rounding.
    for a in (0,1):
        mask=(arm==a)&active
        if mask.any() and not weight[mask].any():
            weight[mask & (ages==ages[mask].min())]=1
    factor=max(reduce(gcd,map(int,weight)),1)
    return Plan(tuple((weight//factor).tolist()),tuple(levels.tolist()),
                not bool(np.any((weight>0)&~known)),int(known.sum()))


def thresholds(o,plan, *, capacity=True, signed=True):
    """Worst lower bounds in the two directions, enforcing sign and uniqueness."""
    days=o["days"]
    fixed=[0,0]
    for d,w in zip(days,plan.weight,strict=True):
        if d["verified"] is None:
            continue
        positive=d["action"]==d["verified"]
        for j in range(2):
            fixed[j]+=w if positive!=bool(j) else (-w if signed else 0)
    messages=o["reports"]
    if plan.audit_only or not messages:
        return fixed
    costs=np.full((2,len(messages),len(days)),np.inf)
    for k,msg in enumerate(messages):
        for i in msg["sources"]:
            d=days[i]
            if d["verified"] is not None:
                if d["verified"]==msg["y"]:
                    costs[:,k,i]=0.
                continue
            w=plan.weight[i]
            pos=d["action"]==msg["y"]
            costs[int(not pos),k,i]=w
            costs[int(pos),k,i]=-w if signed else 0
    values=[]
    for fixed_part,matrix in zip(fixed,costs,strict=True):
        if capacity:
            r,c=linear_sum_assignment(matrix)
            if len(r)!=len(matrix):
                raise ValueError("no feasible assignment")
            values.append(fixed_part+int(matrix[r,c].sum()))
        else:
            values.append(fixed_part+int(matrix.min(axis=1).sum()))
    return values


def product_law(o,plan,a, *, grid, signed=True):
    """Convolve a finite lattice in order of increasing weight, dropping zero terms."""
    v,l,h=(o[k] for k in ("drift","r_min","r_max"))
    vec=np.arange(grid+1,dtype=float)/grid
    points=sorted((w,o["query"]-i,d["verified"] is not None)
                  for i,(d,w) in enumerate(zip(o["days"],plan.weight,strict=True))
                  if w and d["action"]==a)
    divisor=max(reduce(gcd,(w for w,_,_ in points),0),1)
    law=np.ones((grid+1,1))
    for weight,age,known in points:
        w=weight//divisor
        x=np.minimum(1.,vec+v*age)
        plus=(x if known else x*h)[:,None]
        minus=((1.-x)*(1. if known else l))[:,None] if signed else 0.
        middle=np.maximum(0.,1.-plus-minus)
        nxt=np.zeros((grid+1,law.shape[1]+(2*w if signed else w)))
        if signed:
            nxt[:,:-2*w]=minus*law
            nxt[:,w:-w]+=middle*law
            nxt[:,2*w:]+=plus*law
        else:
            nxt[:,:-w]=middle*law
            nxt[:,w:]+=plus*law
        law=nxt
    if not np.isfinite(law).all() or np.max(abs(law.sum(1)-1))>5e-12:
        raise ArithmeticError("invalid envelope")
    vals=np.arange(law.shape[1],dtype=np.int64)-(law.shape[1]//2 if signed else 0)
    return divisor*vals,law


def saturate(laws, threshold):
    """Greatest integer <= threshold accepted by the most favorable corner.

    Changing the statistic downwards only is conservative. This addresses
    empty one-sided acceptance regions, not an inconsistent final intersection.
    """
    low=int(sum(s[0] for s,_ in laws))
    high=int(threshold)
    if high<low:
        raise ValueError("score below support")
    while low<high:
        mid=(low+high+1)//2
        if invert(laws,mid,.05)[1]:
            high=mid-1
        else:
            low=mid
    return low


def interval(o, *, grid=128, capacity=True, signed=True, cap=False, **kwargs):
    if grid<1 or grid & (grid-1):
        raise ValueError("dyadic endpoint grid required")
    plan=design(o,**kwargs)
    scores=thresholds(o,plan,capacity=capacity,signed=signed)
    laws=[product_law(o,plan,a,grid=grid,signed=signed) for a in (0,1)]
    bounds=[invert(laws,k,.05) for k in scores]
    meta={}
    if cap:
        used=[saturate(laws,k) if fail else k for k,(_,fail) in zip(scores,bounds,strict=True)]
        meta.update(saturated=(used!=scores),used=used)
        if used!=scores:
            bounds=[invert(laws,k,.05) for k in used]
    (lo,f),(upper,g)=bounds
    if f or g or lo>-upper:
        return dict(failed=True,lo=-1.,hi=1.,estimate=0.)
    return dict(lo=lo,hi=-upper,estimate=.5*(lo-upper),
                meta=dict(levels=list(plan.levels),audit_only=plan.audit_only,
                          weighted=sum(w>0 for w in plan.weight),scores=scores,**meta))
