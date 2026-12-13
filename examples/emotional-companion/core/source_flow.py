"""Finite-window credit for authorized simulated binary actions.

One state graph carries two reductions: weighted rolling prediction statistics and
a lower bound on directional evidence over *every* feasible completion. No text,
account identifier, model, system prompt or storage. Never randomizes an action.
See experiments/consent/DEV.md for the proxy estimand and additional assumptions.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import fsum, isfinite, prod
from typing import NamedTuple


@dataclass(frozen=True, slots=True)
class Exposure:
    day: int
    context: int
    action: int
    probability: float
    permitted: bool = False


@dataclass(frozen=True, slots=True)
class Reaction:
    positive: bool
    sources: tuple[int, ...]
    hint: int | None = None


class Cell(NamedTuple):
    mass: float
    moments: tuple[float, ...]
    lower: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class Snapshot:
    day: int
    # By (context, action): expected nonempty count, expected sum of signed means.
    moments: tuple[float, ...]
    # Index 2*context + preferred action. Not probabilities of a preference.
    lower: tuple[float, ...]
    # lambda * min(p,1-p) for each eligible draw in each context.
    penalties: tuple[tuple[float, ...], tuple[float, ...]]
    states: int
    feasible_prior: float

    def evidence(self, context: int, direction: int, delta: float = 0.) -> float:
        if context not in (0,1) or direction not in (0,1) or not 0 <= delta <= 2:
            raise ValueError("Unknown context, direction or channel tolerance")
        return self.lower[2*context+direction]/prod(1+w*delta for w in self.penalties[context])

    def radius(self, context: int, direction: int, threshold: float = 80.) -> float | None:
        """Largest supported channel-bias tolerance, or None for no crossing at zero."""
        if not isfinite(threshold) or threshold <= 1:
            raise ValueError("Threshold must exceed one")
        if self.evidence(context,direction)<threshold:
            return None
        if self.evidence(context,direction,2)>=threshold:
            return 2.
        lo,hi=0.,2.
        for _ in range(52):
            mid=(lo+hi)/2
            if self.evidence(context,direction,mid)>=threshold:
                lo=mid
            else:
                hi=mid
        return lo


ZERO=Cell(1.,(0.,)*8,(1.,)*4)
# Each four-bit digit encodes n+ + 4*n-. At most three arrivals per source.
COUNT=tuple((i&3)+(i>>2) for i in range(16))
SIGNED=tuple((i&3)-(i>>2) for i in range(16))
MEAN=tuple(z/n if n else 0. for z,n in zip(SIGNED,COUNT))


def _merge(table, pattern, weight, values, lower):
    """Keep a conditional mean on the sum side, and a path minimum on the other."""
    old=table.get(pattern)
    if old is None:
        table[pattern]=Cell(weight,values,lower)
        return
    combined=old.mass+weight
    r=weight/combined
    table[pattern]=Cell(combined,tuple(a+(b-a)*r for a,b in zip(old.moments,values)),
                        tuple(a if a<b else b for a,b in zip(old.lower,lower)))


def _credit(lower, exposure: Exposure, code: int, stake: float, *, pending: bool):
    p=exposure.probability
    if p==0 or p==1:
        return lower
    # No pending reaction can alter a closed source. A still-open source
    # can receive up to its remaining capacity, all of either sign.
    if pending:
        lo=(SIGNED[code]-(3-COUNT[code]))/3
        hi=(SIGNED[code]+(3-COUNT[code]))/3
    else:
        lo=hi=MEAN[code]
    k=2*exposure.context
    h=stake*(exposure.action-p)/max(p,1-p)
    first,second=h*lo,h*hi
    out=list(lower)
    out[k]*=1-max(first,second)
    out[k+1]*=1+min(first,second)
    return tuple(out)


def _add(values, exposure: Exposure, code: int, weight: float):
    if COUNT[code]:
        i=4*exposure.context+2*exposure.action
        values[i]+=weight
        values[i+1]+=weight*MEAN[code]


class Flow:
    """Advance at the start of day t with day t-1's action and today's arrivals.

    Every state is a vector of pending counts. At closure, past assignments with
    the same residual counts have exactly the same continuations. A hard resource
    limit aborts rather than dropping a low-probability but safety-critical path.
    """
    def __init__(self, *, delay=6, decay=.97, hint=.70, stake=.60, limit=200_000):
        if (type(delay) is not int or not 1<=delay<=12 or not 0<decay<=1
                or not 0<hint<1 or not 0<stake<1 or type(limit) is not int or limit<1):
            raise ValueError("Invalid source-graph controls")
        self.delay=delay
        self.decay=decay
        self.hint=hint
        self.stake=stake
        self.limit=limit
        self._nodes={0:ZERO}
        self._active=()
        self.peak=1
        self.snapshot=Snapshot(0,ZERO.moments,ZERO.lower,((),()),1,1.)

    def _assign(self,nodes,head,t,reaction):
        refs=reaction.sources
        if (type(reaction.positive) is not bool or not isinstance(refs,tuple)
                or not refs or any(type(i) is not int or not 0<=i<t for i in refs)
                or tuple(sorted(set(refs)))!=refs
                or reaction.hint is not None and (type(reaction.hint) is not int or reaction.hint not in refs)):
            raise ValueError("Invalid reaction")
        candidates=[i for i in refs if i>=head]
        if not candidates:
            raise ValueError("All possible sources are already closed")
        n=len(candidates)
        odds=[1/n]*n
        if n>1 and reaction.hint in candidates:
            odds=[self.hint if s==reaction.hint else (1-self.hint)/(n-1) for s in candidates]
        shifts=[(4*(s-head),v) for s,v in zip(candidates,odds)]
        delta=1 if reaction.positive else 4
        out={}
        for pattern,(mass,values,lower) in nodes.items():
            for shift,weight in shifts:
                if COUNT[(pattern>>shift)&15]==3:
                    continue
                w=mass*weight
                if w<=0 or not isfinite(w):
                    raise ArithmeticError("Loss of assignment mass")
                _merge(out,pattern+(delta<<shift),w,values,lower)
                if len(out)>self.limit:
                    raise OverflowError("Source graph exceeds its exact state budget")
        if not out:
            raise ValueError("No feasible attribution within source capacity")
        return out

    def advance(self, exposure: Exposure, reactions=()) -> Snapshot:
        t=self.snapshot.day+1
        p=exposure.probability
        if (type(exposure.day) is not int or exposure.day!=t-1
                or type(exposure.context) is not int or exposure.context not in (0,1)
                or type(exposure.action) is not int or exposure.action not in (0,1)
                or type(p) not in (float,int) or not 0<=p<=1 or type(exposure.permitted) is not bool
                or (0<p<1 and not exposure.permitted)
                or (p in (0,1) and p!=exposure.action)):
            raise ValueError("Invalid, unauthorized or nonchronological action")
        nodes=self._nodes
        active=(*self._active,exposure)
        peak=self.peak
        head=t-len(active)
        penalty=list(self.snapshot.penalties)
        if 0<p<1:
            j=exposure.context
            penalty[j]=(*penalty[j],self.stake*min(p,1-p))
        for reaction in reactions:
            nodes=self._assign(nodes,head,t,reaction)
            peak=max(peak,len(nodes))
        total=fsum(row.mass for row in nodes.values())
        if not 0<total<1.00000001:
            raise ArithmeticError("Invalid assignment normalizer")
        # Close only AFTER today's last arrival, including day s+delay.
        if len(active)==self.delay:
            move,*rest=active
            closed={}
            weight=self.decay**(self.delay-1)
            for pattern,(mass,values,lower) in nodes.items():
                code=pattern&15
                updated=[v*self.decay for v in values]
                _add(updated,move,code,weight)
                _merge(closed,pattern>>4,mass/total,tuple(updated),
                       _credit(lower,move,code,self.stake,pending=False))
            nodes=closed
            active=tuple(rest)
        elif total!=1.:
            nodes={k:Cell(r.mass/total,r.moments,r.lower) for k,r in nodes.items()}
        mean=[0.]*8
        minima=[float("inf")]*4
        for pattern,(mass,values,lower) in nodes.items():
            for i,v in enumerate(values):
                mean[i]+=mass*v
            for move in active:
                code=pattern&15
                _add(mean,move,code,mass*self.decay**(t-1-move.day))
                lower=_credit(lower,move,code,self.stake,pending=True)
                pattern>>=4
            for i,v in enumerate(lower):
                if v<minima[i]:
                    minima[i]=v
        if any(not isfinite(v) or v<=0 for v in minima):
            raise ArithmeticError("Invalid test capital")
        result=Snapshot(t,tuple(mean),tuple(minima),tuple(penalty),len(nodes),total)
        self._nodes=nodes
        self._active=active
        self.peak=peak
        self.snapshot=result
        return result
