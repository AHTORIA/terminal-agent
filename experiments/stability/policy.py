"""R21. A day with a disputed feedback origin is one budget item.

Only (moves, cues) enter the predictor. The running nuisance estimates use
observed margins, never a guessed assignment or forecast. Thus reassigning
a past response changes exactly one measurement and no later covariate.
"""
from collections import defaultdict
from dataclasses import dataclass
from math import fsum, log
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"examples/emotional-companion"))
from core.credit_bounds import Observation, CreditBounds
if __package__:
    from .recourse import Extra
else:
    from recourse import Extra

CONTEXTS=(0,1)
BUDGETS=(0,1,2,4)
RISK=log(80.)  # 2 directions x 2 contexts at 0.05, separate per method/person.
MODES=("paired","raw","action","response","unpooled","unhinted")
HAZARD=1/24
GAIN=.8


def bit(v):
    return type(v) is int and v in (0,1)


def grouped(moves,cues,collapse):
    if not all(bit(c) and bit(a) for c,a in moves):
        raise ValueError("Each move needs a context and an action bit")
    by_key={}
    for pos,(sign,sources,hint) in enumerate(cues):
        if (type(sign) is not bool or type(sources) is not tuple
                or not all(type(i) is int and 0<=i<len(moves) for i in sources)
                or tuple(sorted(set(sources)))!=sources
                or (hint is not None and (type(hint) is not int or hint not in sources))):
            raise ValueError("Invalid source set, reaction or hint")
        if not sources:
            continue
        key=sources,hint,None if collapse else pos
        by_key.setdefault(key,[]).append(1 if sign else -1)
    return [(src,hint,sum(values)/len(values)) for (src,hint,_),values in by_key.items()]


class Margins:
    """Cumulative slot-specific sign means with four zero pseudo-observations."""
    def __init__(self):
        self.stats=defaultdict(lambda:[0.,0])

    def before(self,key):
        n,t=self.stats.get(key,(0.,0))
        return n/(4+t)

    def learn(self,key,value):
        stat=self.stats[key]
        stat[0]+=value
        stat[1]+=1


@dataclass(frozen=True)
class Interval:
    day: Observation
    absolute: float


def contrast(pieces):
    if not pieces:
        return None
    # Every retained reaction cluster has equal mass. Its origin may be
    # any eligible action or none. Other contexts contribute exactly zero.
    total=fsum(cap for _,cap,_ in pieces)
    average=fsum(fsum(w*z for w,z in zip(weights,zs,strict=True))
                 for weights,_,zs in pieces)/total
    lower=fsum(min(0.,*zs) for _,_,zs in pieces)/total
    upper=fsum(max(0.,*zs) for _,_,zs in pieces)/total
    absolute=fsum(max(map(abs,zs)) for _,_,zs in pieces)/total
    # At most 0.20 sign-scale error in each marginal in RMS under the
    # specified attribution -> 0.04 in the unnormalised covariance.
    # This is a sensitivity assumption, not a measured calibration bound.
    clip=lambda x:max(-1.,min(1.,x))
    low,high=clip(lower),clip(upper)
    return Interval(Observation(min(high,max(low,average)),low,high,.04*len(pieces)/total),
                    min(1.,max(absolute,abs(low),abs(high))))


class Encoder:
    def __init__(self,mode="paired"):
        if mode not in MODES:
            raise ValueError("Unknown measurement")
        self.mode=mode
        self.x,self.y=Margins(),Margins()

    def observe(self,moves,cues):
        rows=grouped(moves,cues,self.mode!="unpooled")
        # The signature, position and structure are visible before the
        # orientation/sign values for purposes of the conditional null.
        x=[2*a-1 for _,a in moves]
        x_key=[(c,i) for i,(c,_) in enumerate(moves)]
        mu=[0. if self.mode in ("raw","response") else self.x.before(k) for k in x_key]
        results=[[],[]]
        for j,(sources,hint,y) in enumerate(rows):
            nu=0. if self.mode in ("raw","action") else self.y.before(j)
            nominal=[3 if i==hint and self.mode!="unhinted" else 1 for i in sources]
            weights=tuple(w/sum(nominal) for w in nominal)
            for c in sorted({moves[i][0] for i in sources}):
                z=tuple((x[i]-mu[i])*(y-nu) if moves[i][0]==c else 0. for i in sources)
                cap=max((1+abs(mu[i]))*(1+abs(nu)) for i in sources if moves[i][0]==c)
                results[c].append((weights,cap,z))
        for key,value in zip(x_key,x,strict=True):
            self.x.learn(key,value)
        for j,(_,_,value) in enumerate(rows):
            self.y.learn(j,value)
        return tuple(contrast(parts) for parts in results)


def variant(item,model):
    if item is None:
        return None
    obs=item.day
    if model=="withdraw":
        return Observation(obs.value,min(0.,obs.value),max(0.,obs.value),obs.bias)
    if model=="invert":
        return Observation(obs.value,-item.absolute,item.absolute,obs.bias)
    if model=="perfect":
        return Observation(obs.value,obs.low,obs.high,0.)
    return obs


def suffix(mode,budget):
    return "k"+str(budget) if mode=="paired" else "k_"+mode+str(budget)


class Family:
    def __init__(self):
        self.encoders={mode:Encoder(mode) for mode in MODES}
        self.extra=Extra()
        self.filters={}
        for mode in (*MODES,"fixed","fast","withdraw","invert","perfect"):
            maximum=4 if mode=="paired" else 1
            h={"fixed":0.,"fast":1/8}.get(mode,HAZARD)
            self.filters[mode]=[CreditBounds(maximum,hazard=h,gain=GAIN) for _ in CONTEXTS]

    def advance(self,moves,cues):
        records={k:enc.observe(moves,cues) for k,enc in self.encoders.items()}
        self.extra.consume(records)
        for mode,filters in self.filters.items():
            for f,item in zip(filters,records.get(mode,records["paired"]),strict=True):
                f.update(variant(item,mode))

    def scores(self):
        result={}
        for mode,filters in self.filters.items():
            for b in (BUDGETS if mode=="paired" else (0,1)):
                if mode in ("withdraw","invert") and not b:
                    continue
                result[suffix(mode,b)]=tuple(f.margin(b) for f in filters)
        return result

    def wealth(self):
        return {suffix(mode,b):tuple(f.log_evidence(b) for f in self.filters[mode])
                for mode in ("paired","raw","perfect") for b in (0,1)}


def measure(observed, *, include_decision_scores=False):
    """Return T prequential choices and margins, plus T post-day diagnostics.

    Post-day statistics include the final update to test ever-crossing. They
    are not used to score predictions made earlier on the same day.
    """
    family=Family()
    def state():
        base=family.scores()
        extra=family.extra.scores(family.filters)
        return ({**base,**{k:a for k,(a,m) in extra.items()}},
                {**base,**{k:m for k,(a,m) in extra.items()}})
    previous,support=state()
    values={k:[] for k in previous}
    decisions={k:[] for k in previous}
    margins={k:[] for k in previous}
    ledger=[]
    iterator=iter(observed)
    while True:
        actions={}
        for k,scores in previous.items():
            old=decisions[k][-1] if decisions[k] else (0,0)
            actions[k]=tuple(int(s>0.) if abs(s)>1e-12 else a for s,a in zip(scores,old))
        try:
            moves,cues=next(iterator)
        except StopIteration:
            return (decisions,margins,ledger,values) if include_decision_scores else (decisions,margins,ledger)
        for k,action in actions.items():
            decisions[k].append(action)
            margins[k].append(support[k])
            values[k].append(previous[k])
        family.advance(moves,cues)
        previous,support=state()
        ledger.append(family.wealth())
