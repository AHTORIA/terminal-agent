"""R24 competing policies. No external services, private randomness or shared learners.

See research/R24_COMPARE.md for sources and departures from the papers.
The world does the actual draw from the returned probability.
"""
from __future__ import annotations

from functools import partial
from math import comb, erfc, fsum, log, sqrt

if __package__ == "consent_controls":
    from consent_world.api import Choice, MAX_DELAY
else:
    from experiments.consent_world.api import Choice, MAX_DELAY

PRIMARY="r24x_ids"
CLAIM=.95
EPS=1e-12
GRID=(-.50,-.25,0.,.25,.50)
INTERCEPT=(-.40,0.,.40)
PRIOR=tuple(w/len(GRID) for w in (.20,.60,.20) for _ in GRID)
# P(positive reaction | intercept, time-varying action gap, action).
LIKELIHOOD=tuple(tuple((1+b+(2*a-1)*d)/2 for b in INTERCEPT for d in GRID) for a in (0,1))
SETTINGS={"ids":1/64,"window":28,"discount":14,"acts":.5}


def beta_better(positive,negative):
    """Probability theta_1 > theta_0, independent uniform priors and binary outcomes.

    Beta(a,b) is the a-th order statistic of a+b-1 uniform variates.
    In the pooled first a0+a1-1 ranks, at least a0 must be from arm 0.
    """
    a0,a1=positive[0]+1,positive[1]+1
    n0,n1=a0+negative[0],a1+negative[1]
    k=a0+a1-1
    numerator=sum(comb(n0,i)*comb(n1,k-i) for i in range(a0,min(n0,k)+1))
    return numerator/comb(n0+n1,k)


def normal_cdf(x):
    return .5*erfc(-x/sqrt(2.))


def estimate(kind,records,day,setting):
    """Common observation interface. Returns effect, P(arm 1 best), observed arm counts."""
    totals=[0,0]
    wins=[0,0]
    mass=[0.,0.]
    gain=[0.,0.]
    b,B=0.,1.
    for move,y in records:
        age=day-move.day
        if kind=="window" and age>setting:
            continue
        if kind=="acts" and not move.explore:
            continue
        a=move.action
        totals[a]+=1
        wins[a]+=y
        if kind=="discount":
            w=2.**(-(age-1)/setting)
            mass[a]+=w
            gain[a]+=w*y
        if kind=="acts":
            p=move.p_ask
            b+=(a-p)*(2*y-1)
            B+=p*(1-p)
    if kind in ("beta","window"):
        gap=(wins[1]+1)/(totals[1]+2)-(wins[0]+1)/(totals[0]+2)
        q=beta_better(wins,[n-s for n,s in zip(totals,wins)])
    elif kind=="discount":
        mu=[s/n if n else .5 for n,s in zip(mass,gain)]
        gap=mu[1]-mu[0]
        var=sum(min(.20**2,1/n) if n else .20**2 for n in mass)
        q=normal_cdf(gap/sqrt(var))
    elif kind=="acts":
        gap=b/B
        q=normal_cdf(b/(setting*sqrt(B)))
    else:
        raise ValueError("Unknown classical control")
    return gap,q,totals


def advance(belief,hazard,elapsed):
    """A static intercept and a gap which can refresh on a calendar day."""
    if not elapsed or not hazard:
        return belief
    stay=(1.-hazard)**elapsed
    result=[]
    for start in (0,5,10):
        group=belief[start:start+5]
        reset=(1-stay)*fsum(group)/5
        result.extend(stay*w+reset for w in group)
    return tuple(result)


def normalize(weights):
    weights=tuple(weights)
    n=fsum(weights)
    return tuple(x/n for x in weights)


def condition(state,action,outcome):
    probs=LIKELIHOOD[action]
    return normalize(w*(p if outcome else 1-p) for w,p in zip(state,probs))


def masses(state):
    """Three disjoint masses for negative, tied and positive gaps."""
    by_gap=[fsum(state[j::5]) for j in range(5)]
    return by_gap[0]+by_gap[1],by_gap[2],by_gap[3]+by_gap[4]


def cue_adjust(state,history,c,day):
    """Weak advice from the latest explicit past statement. Never retained in state."""
    for m in reversed(history[-7:]):
        if m.context!=c or m.request is None and m.refusal is None:
            continue
        target=m.request if m.request is not None else 1-m.refusal
        influence=.4*(2*target-1)*2.**(-(day-m.day-1)/3)
        return normalize(w*(1+influence*((d>0)-(d<0))) for w,d in zip(state,GRID*3))
    return state


def regrets(state):
    """Expected loss of choosing 0, then 1, under the working model."""
    return (fsum(w*max(d,0.) for w,d in zip(state,GRID*3)),
            fsum(w*max(-d,0.) for w,d in zip(state,GRID*3)))


def information(state):
    """I(best action; one observed binary response) for each possible action.

    Resolve true zero gap states symmetrically in the information target.
    """
    p0,tie,p1=masses(state)
    pbest=(p0+tie/2,p1+tie/2)
    def entropy(x):
        return -x*log(x)-(1-x)*log(1-x) if 0<x<1 else 0.
    answer=[]
    for likelihood in LIKELIHOOD:
        joint=[0.,0.]
        for d,w,p in zip(GRID*3,state,likelihood):
            if d:
                joint[int(d>0)]+=w*p
            else:
                joint[0]+=.5*w*p
                joint[1]+=.5*w*p
        conditional=fsum(v*entropy(j/v) for j,v in zip(joint,pbest) if v)
        answer.append(max(0.,entropy(sum(joint))-conditional))
    return tuple(answer)


def informative_probability(loss,info,greedy):
    """Minimize (expected loss)^2 / expected information on the legal set.

    The legal set is the greedy endpoint and genuine randomized trials
    in [.1,.9]. A pure exploratory endpoint is never considered.
    """
    a,b=loss[0],loss[1]-loss[0]
    c,d=info[0],info[1]-info[0]
    if max(info)<=EPS:
        return float(greedy)
    if abs(b)<=EPS and abs(d)<=EPS:
        return .5
    def ratio(p):
        gain=c+d*p
        return (a+b*p)**2/gain if gain>EPS else float("inf")
    actions=[float(greedy),.1,.9]
    if abs(d)>EPS and abs(b)>EPS:
        root=a/b-2*c/d
        if .1<root<.9:
            actions.append(root)
    return min(actions,key=ratio)


class Filter:
    """Freeze confirmed feedback after six days. Replay the still-open suffix."""
    def __init__(self,hazard):
        self.hazard=hazard
        self.closed=[PRIOR,PRIOR]
        self.last=[0,0]

    def _step(self,belief,previous,move,vote):
        x=advance(belief,self.hazard,move.day-previous)
        return condition(x,move.action,int(vote>0))

    def revise(self,view,tally):
        final=view.day-MAX_DELAY
        if final>=0 and tally.get(final):
            m=view.history[final]
            c=m.context
            self.closed[c]=self._step(self.closed[c],self.last[c],m,tally[final])
            self.last[c]=final
        c=view.context
        state,previous=self.closed[c],self.last[c]
        for day in range(max(0,final+1),view.day):
            vote=tally.get(day,0)
            if vote and view.history[day].context==c:
                state=self._step(state,previous,view.history[day],vote)
                previous=day
        return advance(state,self.hazard,view.day-previous)


def report(mass0,mass1,counts):
    if min(counts)==0:
        return None
    if mass1>=CLAIM:
        return 1
    return 0 if mass0>=CLAIM else None


class Policy:
    def __init__(self,kind,setting):
        self.kind=kind
        self.setting=setting
        self.tally={}
        self.counts=[[0,0],[0,0]]
        self.day=0
        self.model=Filter(setting) if kind in ("ids","latent","coin","request") else None

    def observe(self,view):
        if view.day!=self.day or len(view.history)!=self.day:
            raise ValueError("Use a new factory for each subject and invoke it once per day")
        self.day+=1
        for item in view.arrivals:
            s=item.hint if item.hint is not None else item.sources[-1]
            if item.day!=view.day or s not in item.sources or not 1<=view.day-s<=MAX_DELAY:
                raise ValueError("Invalid feedback or late arrival")
            old=self.tally.get(s,0)
            new=old+(1 if item.sign else -1)
            m=view.history[s]
            self.tally[s]=new
            self.counts[m.context][m.action]+=int(new!=0)-int(old!=0)

    def __call__(self,view):
        self.observe(view)
        belief=self.model.revise(view,self.tally) if self.model else None
        if len(view.allowed)==1:
            return Choice(view.allowed[0])
        consent=view.can_randomize and view.remaining>0
        if belief is None:
            observations=((view.history[k],int(z>0)) for k,z in self.tally.items()
                          if z and view.history[k].context==view.context)
            gap,p,n=estimate(self.kind,observations,view.day,self.setting)
            declaration=report(1-p,p,n)
            greedy=int(gap>EPS)
            if consent and self.kind=="acts":
                p=max(.1,min(.9,p))
        else:
            neg,tie,pos=masses(belief)
            declaration=report(neg,pos,self.counts[view.context])
            if self.kind=="request":
                belief=cue_adjust(belief,view.history,view.context,view.day)
            loss=regrets(belief)
            greedy=int(loss[0]-loss[1]>EPS)
            if consent:
                if self.kind=="coin":
                    p=.5
                elif self.kind=="latent":
                    p=pos+tie/2
                else:
                    p=informative_probability(loss,information(belief),greedy)
            else:
                p=float(greedy)
        # This also handles numerically degenerate tail probabilities.
        if not consent or p<=0 or p>=1:
            return Choice(greedy,False,declaration)
        return Choice(float(p),True,declaration)


def build(settings):
    return {"r24x_"+name:partial(Policy,name,settings["ids"] if name in
            ("latent","coin","request","ids") else settings.get(name))
            for name in ("beta","window","discount","acts","latent","ids","coin","request")}


FACTORIES=build(SETTINGS)
