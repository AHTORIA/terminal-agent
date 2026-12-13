"""Development follow-up. Separate the current decision from a durable conclusion.

At a score in [l,h], the worst regret for choosing 0 is max(0,h),
and for choosing 1 it is max(0,-l). Sticky consensus, lower credibility
and the reversible choice answer different questions. This module uses no labels.
"""
from __future__ import annotations

from math import copysign
from core.credit_bounds import CreditBounds


def regret(bounds):
    lo,hi=bounds
    return max(hi,0.)+min(lo,0.)


class Retract(CreditBounds):
    """Stress hypothesis: contradictory feedback may also invalidate old support.

    This is a deterministic score update, not an HMM likelihood, and is
    never used to form a new statistical test. Fixed hazard must be positive.
    """
    def __init__(self,*,hazard=1/24,rate=1.):
        if not 0<hazard<=.5 or not 0<=rate<=1:
            raise ValueError("Expected a decaying state and at most one-for-one retirement")
        super().__init__(budget=1,hazard=hazard)
        self.rate=rate

    def _extend(self,prior,value):
        x=self._transition(prior[0])
        if x*value<0:
            x-=copysign(self.rate*min(abs(x),abs(value)),x)
        return x+value,0.


class Extra:
    def __init__(self):
        self.filters={k:[Retract(rate=r) for _ in range(2)]
                      for k,r in (("retire",1.),("half",.5))}

    def consume(self,records):
        for fs in self.filters.values():
            for f,r in zip(fs,records["paired"],strict=True):
                f.update(r.day if r else None)

    def scores(self,common):
        # A claim at a given absolute score is a separate diagnostic from
        # a current action. For advice, use only the corresponding durable
        # interval margin for claims, never the optimistic endpoint.
        result={}
        for key,fam in self.filters.items():
            for b in (0,1):
                score=tuple(f.margin(b) for f in fam)
                result[key+str(b)]=(score,score)
        for key,fs in {**self.filters,**{k:common[k] for k in
                       ("paired","fixed","fast","raw","withdraw","invert")}}.items():
            name="adv_"+key
            action=tuple(regret(f.bounds(1)) for f in fs)
            claim=tuple(f.margin(1) for f in fs)
            result[name]=(action,claim)
        return result
