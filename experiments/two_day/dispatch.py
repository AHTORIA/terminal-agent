"""A causal physical witness for R37. All small examples use exact fractions.

The mechanism has only a one-bit hidden backlog. The visible symbols can be
uniformly permuted within their day. Here a pair is represented by sorted bits.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as Q
from collections import defaultdict
from itertools import product


@dataclass(frozen=True)
class Pending:
    bit: int
    prob: Q    # P(pending=1 | public path, world, actions)
    lo: Q
    hi: Q

    def validate(self):
        if type(self.bit) is not int or self.bit not in (0,1):
            raise ValueError("Need a single actual bit")
        if not 0 <= self.lo <= self.prob <= self.hi <= 1:
            raise ValueError("Posterior outside the public envelope")
        if (self.bit==1 and not self.prob) or (self.bit==0 and self.prob==1):
            raise ValueError("A zero-probability state was visited")


def kernel(old: Pending | None, bit: int, p: Q, h: Q):
    """Conditional output distribution given today's newly available bit.

    Each row consists of a public batch, new backlog and probability.
    Both input bits have already been generated. No future input is used.
    """
    if (type(bit) is not int or bit not in (0,1) or type(h) not in (int,Q)
            or type(p) not in (int,Q) or not Q(1,2)<=h<=1 or not 1-h<=p<=h):
        raise ValueError("Impossible input")
    if not (p if bit else 1-p):
        raise ValueError("An impossible bit was supplied")
    if old is None:
        return [((),Pending(bit,p,1-h,h),Q(1))]
    old.validate()
    x,lo,hi=old.prob,old.lo,old.hi
    if hi*h>lo or (1-lo)*h>1-hi or not 0<lo<=hi<1:
        raise ValueError("Envelope cannot be extended")
    split=Q(0)
    if old.bit==1:
        if bit==0:
            split=Q(x-lo,x*(1-p))
        post=Pending(bit,Q(x*p,lo),1-h,Q(hi*h,lo))
    else:
        if bit==1:
            split=Q(hi-x,(1-x)*p)
        post=Pending(bit,1-Q((1-x)*(1-p),1-hi),1-Q((1-lo)*h,1-hi),h)
    if not 0<=split<=1:
        raise ArithmeticError("Invalid branch mass")
    result=[]
    if split<1:
        post.validate()
        result.append(((old.bit,),post,1-split))
    if split:
        if old.bit==bit:
            raise ArithmeticError("Double release must be mixed")
        result.append(((0,1),None,split))
    return result


def public_law(heights):
    """Compute only public probabilities, without knowing any world parameters."""
    states={((),None):Q(1)}
    for h in heights:
        if type(h) not in (int,Q) or not Q(1,2)<=h<=1:
            raise ValueError("Require exact heights in [1/2,1]")
        new=defaultdict(Q)
        for (path,bounds),mass in states.items():
            if bounds is None:
                new[path+((),),(1-h,h)] += mass
                continue
            lo,hi=bounds
            if hi*h>lo or (1-lo)*h>1-hi or not 0<lo<=hi<1:
                raise ValueError("Infeasible public law")
            options=[
                ((1,),(1-h,Q(hi*h,lo)),lo),
                ((0,),(1-Q((1-lo)*h,1-hi),h),1-hi),
                ((0,1),None,hi-lo)]
            for batch,env,prob in options:
                if prob:
                    new[path+(batch,),env] += mass*prob
        states=new
    return {path:mass for (path,_),mass in states.items()}


def path_law(heights, actual):
    """Enumerate hidden bits and random branches, checking real source dates.

    When the horizon expires, any backlog is released at the next instant.
    The resulting late report is checked but excluded from the public path.
    """
    states={((),None):Q(1)}
    for i,(h,p) in enumerate(zip(heights,actual,strict=True)):
        new=defaultdict(Q)
        for (path,old),mass in states.items():
            if sum(map(len,path)) != i-int(old is not None):
                raise ArithmeticError("Source count mismatch")
            for bit,prob in enumerate((1-p,p)):
                if prob:
                    for batch,post,w in kernel(old,bit,p,h):
                        hidden=[bit] if old is None else [old.bit,bit]
                        if tuple(sorted(hidden))!=tuple(sorted(batch+(() if post is None else (post.bit,)))):
                            raise ArithmeticError("Source changed or duplicated")
                        if old is not None and (len(batch)==0 or old.bit not in batch):
                            raise ArithmeticError("Overdue bit did not report")
                        if post is not None and post.bit!=bit:
                            raise ArithmeticError("Only the new source can wait")
                        new[path+(batch,),post] += mass*prob*w
        states=new
    observed=defaultdict(Q)
    positive=defaultdict(Q)
    for (path,post),mass in states.items():
        if sum(map(len,path))+int(post is not None)!=len(heights):
            raise ArithmeticError("A source was lost")
        observed[path]+=mass
        if post and post.bit:
            positive[path]+=mass
    for (path,post) in states:
        if post and positive[path]!=post.prob*observed[path]:
            raise ArithmeticError("Bayesian update mismatch")
    if sum(observed.values())!=1:
        raise ArithmeticError("Missing mass")
    return dict(observed)


def corners(heights):
    """Endpoint probabilities independently chosen on every date, plus an interior path."""
    reference=public_law(heights)
    checked=0
    for loc in product(*(sorted({1-h,h}) for h in heights)):
        if path_law(heights,loc)!=reference:
            raise ArithmeticError("Observable law depends on endpoints")
        checked+=1
    middle=[(1-h)+(2*h-1)*Q(i+1,len(heights)+1) for i,h in enumerate(heights)]
    if path_law(heights,middle)!=reference:
        raise ArithmeticError("An interior path failed")
    return checked+1,len(reference)
