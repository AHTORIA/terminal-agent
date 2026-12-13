"""R24 policies. Synthetic intervention only. Never imported by the live chat graph."""
from dataclasses import dataclass
from functools import partial
from math import isfinite
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/"examples/emotional-companion/core"),str(ROOT)]
from source_flow import Exposure, Flow, Reaction
from experiments.consent_world.api import Choice, MAX_DELAY, MAX_ECHOES


@dataclass(frozen=True)
class Spec:
    half: int = 21
    hint: float = .7
    strategy: str = "active"
    information: float = .65
    polarity: float = 5.
    intercept: float | None = 4.
    cue: float = 0.
    method: str = "soft"
    contextual: bool = True

    def __post_init__(self):
        if (self.strategy not in ("active","greedy","coin") or self.half<0
                or not 0<self.hint<1 or not 0<self.information<=64
                or not 0<self.polarity<100 or not 0<=self.cue<=100
                or self.intercept is not None and not 0<self.intercept<1000
                or self.method not in ("soft","hard","assigned","random_only")):
            raise ValueError("Invalid policy")

    @property
    def discount(self):
        return 2**(-1/self.half) if self.half else 1.


def moments(spec: Spec, c, values, previous):
    """Eliminate the nuisance intercept from discounted least squares."""
    if not spec.contextual:
        a,b,d,e=(x+y for x,y in zip(values[:4],values[4:]))
        nc,sc=map(sum,zip(*previous))
    else:
        a,b,d,e=values[4*c:4*c+4]
        nc,sc=previous[c]
    weight=a+d
    skew=d-a
    denom=0 if spec.intercept is None else 1/(weight+spec.intercept)
    precision=weight+spec.polarity+spec.cue*nc-skew*skew*denom
    measurement=e-b+spec.cue*sc-skew*(b+e)*denom
    if not isfinite(measurement+precision) or precision<=0:
        raise ArithmeticError("Singular or invalid information update")
    return measurement/precision,1/precision


def allocate(spec, margin, uncertainty, allowed):
    """Maximum immediate signed return + η V 4p(1-p), legal mixture or endpoint."""
    greedy=int(margin>1e-12)
    if spec.strategy=="greedy" or not allowed:
        return float(greedy)
    if spec.strategy=="coin":
        return .5
    reward=spec.information*uncertainty
    p=min(.9,max(.1,.5+margin/(4*reward)))
    advantage=(p-greedy)*2*margin+reward*4*p*(1-p)
    return p if advantage>1e-12 else float(greedy)


class Policy:
    def __init__(self,spec):
        if MAX_ECHOES!=3:
            raise ValueError("Changed world contract")
        self.spec=spec
        self.flow=Flow(delay=MAX_DELAY,decay=spec.discount,hint=spec.hint)
        self.past=[(0.,0.),(0.,0.)]
        self.raw={}
        self.radius=None
        self.margin=None
        self.closed=False

    def _consume(self,v):
        m=v.history[-1]
        if m.explore != (0<m.p_ask<1):
            raise ValueError("Missing assignment")
        x=Exposure(m.day,m.context,m.action,m.p_ask,m.can_randomize)
        events=[]
        for r in v.arrivals:
            if r.day!=v.day:
                raise ValueError("Wrong arrival time")
            events.append(Reaction(r.sign,r.sources,r.hint))
        self.flow.advance(x,events)
        self.past=[(n*self.spec.discount,y*self.spec.discount) for n,y in self.past]
        if m.request is not None or m.refusal is not None:
            direction=m.request if m.request is not None else 1-m.refusal
            n,y=self.past[m.context]
            self.past[m.context]=(n+1,y+2*direction-1)
        if self.spec.method!="soft":
            for r in events:
                day=r.hint if r.hint is not None and v.day-r.hint<=MAX_DELAY else r.sources[-1]
                n,y=self.raw.get(day,(0,0))
                self.raw[day]=(n+1,y+2*int(r.positive)-1)

    def _values(self,v):
        if self.spec.method=="soft":
            return self.flow.snapshot.moments
        # Deliberate ablations, never affect the certificate. "hard" uses a
        # single guessed source, "assigned" also treats echoes as independent.
        out=[0.]*8
        rho=self.spec.discount
        for i,(n,y) in self.raw.items():
            m=v.history[i]
            if self.spec.method=="random_only" and not m.explore:
                continue
            j=4*m.context+2*m.action
            w=rho**(v.day-i-1)
            if self.spec.method=="assigned":
                w*=n
            out[j]+=w
            out[j+1]+=w*y/n
        return tuple(out)

    def __call__(self,v):
        if self.closed or len(v.history)!=v.day or (v.day and self.flow.snapshot.day!=v.day-1):
            raise ValueError("Policy can consume a history only once")
        if v.day:
            self._consume(v)
        elif self.margin is not None:
            raise ValueError("Reuse of a personal history")
        c=v.context
        self.margin,uncertainty=moments(self.spec,c,self._values(v),self.past)
        self.greedy=int(self.margin>1e-12)
        self.uncertainty=uncertainty
        self.radius=None
        if len(v.allowed)==1:
            return Choice(v.allowed[0])
        ok=v.can_randomize and v.remaining>0
        p=allocate(self.spec,self.margin,uncertainty,ok)
        # Only contrasting experiments receive a separate evidence signal.
        # Do not publish an opposite direction or a free-action tie as a claim.
        if abs(self.margin)>1e-12 and self.flow.snapshot.evidence(c,self.greedy)>80.+1e-9:
            self.radius=self.flow.snapshot.radius(c,self.greedy)
        return Choice(p,0<p<1,None if self.radius is None else self.greedy)


def factory(spec):
    return partial(Policy,spec)
