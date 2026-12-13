"""R33 sealed generator. Method authors use api.py until release."""
from __future__ import annotations

from hashlib import sha256, shake_256
from struct import unpack
from typing import NamedTuple

from .api import BUDGETS, QUERY, MAX_DELAY, SIZES, _authorize

N=4096
DOMAINS={
    "dev": bytes.fromhex("7a4970a747a2e10eda6108b6a051193abb549f2484a6e2d7"),
    "calibration": bytes.fromhex("59fd535e4075724fce39029f1dbee6229f34ab7aa20c3e84"),
    "test": bytes.fromhex("1ab8c8a525a954c91e782723eaf9bb1910c0e6984679e68d"),
}


class Design(NamedTuple):
    mode: str
    drift: int
    lower: int
    upper: int
    permit: str
    channel: str
    delivery: str
    levels: tuple[int,...]
    size: int
    valid: bool=True


ONE=(0,)
PAIR=(0,1)
THREE=(-1,0,1)
FIVE=(-2,-1,0,1,2)


def _catalog(split):
    d=Design
    if split=="dev":
        return (
            d("level",0,N,N,"all","fixed","immediate",ONE,640),
            d("null",3,896,3264,"patchy","turn","mixed",ONE,0),
            d("trend",4,2816,2816,"patchy","fixed","mixed",PAIR,360),
            d("channel",0,1536,3584,"all","paired","mixed",PAIR,416),
            d("static_fan",0,256,3840,"patchy","balanced","dense",THREE,896),
            d("tail",6,256,3840,"shut","balanced","mixed",THREE,0),
            d("tail",6,256,3840,"return","balanced","mixed",THREE,0),
            d("shock",4,2816,2816,"patchy","fixed","mixed",ONE,360,False),
        )
    if split=="calibration":
        return (
            d("level",0,N,N,"patchy","fixed","immediate",ONE,896),
            d("null",0,1024,3456,"patchy","turn","dense",ONE,0),
            d("trend",5,3008,3008,"patchy","fixed","mixed",PAIR,432),
            d("channel",0,1280,3648,"all","paired","dense",PAIR,480),
            d("static_fan",0,256,3840,"patchy","balanced","mixed",THREE,1056),
            d("tail",8,256,3840,"shut","balanced","dense",THREE,0),
            d("tail",8,256,3840,"return","balanced","dense",THREE,0),
            d("tail",8,256,3840,"shut","honest","dense",THREE,0),
        )
    if split!="test":
        raise ValueError("Unknown partition")
    return (
        d("level",0,N,N,"all","fixed","immediate",ONE,1120),
        d("null",4,896,3456,"patchy","turn","dense",ONE,0),
        d("trend",6,3072,3072,"patchy","fixed","reverse",PAIR,560),
        d("channel",0,1152,3776,"all","paired","reverse",PAIR,352),
        d("pulse",9,896,3456,"patchy","turn","dense",ONE,560),
        d("static_fan",0,256,3840,"patchy","balanced","reverse",FIVE,1344),
        d("tail",10,256,3840,"shut","balanced","dense",FIVE,0),
        d("offset",6,256,3840,"shut","balanced","reverse",THREE,400),
        d("tail",10,256,3840,"shut","honest","dense",THREE,0),
        d("tail",10,256,3840,"return","balanced","dense",THREE,0),
        d("shock",6,3072,3072,"patchy","fixed","reverse",ONE,560,False),
        d("bad_rate",6,3072,3072,"patchy","broken","reverse",ONE,560,False),
    )


class Ticket(NamedTuple):
    spec: Design
    key: bytes
    level: int
    cluster: str
    person: str
    scene: str
    budget: float


def _tape(key,day):
    stream=shake_256(b"r33/noise/"+key+day.to_bytes(2,"big")).digest(40)
    return tuple(x>>4 for x in unpack(">20H",stream))


def _tickets(split,preregistered=False):
    _authorize(split,preregistered)
    designs=_catalog(split)
    nc,rem=divmod(SIZES[split],len(designs))
    if rem:
        raise ValueError("Uneven design")
    jobs=[]
    for i,spec in enumerate(designs):
        group=sha256(b"r33/scene/"+DOMAINS[split]+bytes([i])).digest()
        for j in range(nc):
            key=sha256(b"r33/unit/"+group+j.to_bytes(2,"big")).digest()
            cluster=sha256(b"r33/cluster/"+key).hexdigest()[:24]
            for level in spec.levels:
                uid=sha256(b"r33/world/"+key+bytes([level+8])).hexdigest()[:24]
                for b,q in enumerate(BUDGETS):
                    order=sha256(b"r33/shuffle/"+uid.encode()+bytes([b])).digest()
                    jobs.append((order,Ticket(spec,key,level,cluster,uid,group.hex()[:8],q)))
    return [job for _,job in sorted(jobs)]


def _cutoff(person):
    return 128+person[6]//256


def _permission(spec,person,t,tape):
    if spec.permit=="all":
        return True
    if spec.permit=="patchy":
        quiet=(t+person[4])%83<24
        return tape[0]<(576 if quiet else 3456)
    # A later permitted window is a design variable, independent of outcomes.
    return t<_cutoff(person) or (spec.permit=="return" and t>=212 and tape[0]<3584)


def _means(spec,person,t,level):
    center=2016+person[0]//64
    direction=1-2*(person[1]//2048)
    effect=spec.size+person[2]//32-64
    mode=spec.mode
    if mode=="null":
        center+=spec.drift*(abs(t-128)-64)
        effect=0
    elif mode=="trend":
        if level:
            effect-=spec.drift*min(208,256-t)
    elif mode=="pulse":
        pivot=136+person[3]//128
        effect=max(-effect,min(effect,spec.drift*(t-pivot)))
    elif mode=="static_fan":
        wobble=person[2]//64-32
        effect=level*(spec.size//max(spec.levels))+wobble
    elif mode in ("tail","offset"):
        # At the first day without permission the means still agree. All
        # alternative tails are coupled through the last authorized day.
        bias=0 if mode=="tail" else spec.size+person[2]//32-64
        effect=bias+level*(spec.drift//max(spec.levels))*max(0,t-_cutoff(person))
    elif mode=="shock":
        if t>=224+person[3]//256:
            effect=-effect
    return center-direction*effect,center+direction*effect


def _mass(person,t,arm):
    # Vary the *joint* mass of each reported sign by time and arm, independently
    # of the hidden branch. Missing mass determines a different true utility.
    phase=(t//37+person[7]+arm)%3
    return (384+16*phase,432-16*phase)


def _retention(spec,person,t,arm,level,u):
    if spec.channel=="balanced":
        c0,c1=_mass(person,t,arm)
        return ((c0,N-u),(c1,u))
    if spec.channel=="honest":
        return ((2560,N),(2560,N))
    low,high=spec.lower,spec.upper
    preferred=person[5]//2048
    if (spec.channel=="paired" and level==1) or spec.channel=="turn":
        pivot=112+person[8]//128
        preferred^=int(t>=pivot)
    if spec.channel=="broken":
        # Same public design as a valid trend. Only response selection breaks.
        low,high=192,3968
        preferred^=int(t>=176)
    rates=(low,high) if preferred==arm else (high,low)
    return ((rates[0],N),(rates[1],N))


def _potential(spec,person,t,arm,level,u,tape):
    rates=_retention(spec,person,t,arm,level,u)
    draw=tape[4+arm]
    if spec.channel=="balanced":
        c0,c1=_mass(person,t,arm)
        if draw<c0+c1:
            return int(draw>=c0),True,rates
        return int(draw-c0-c1<u-c1),False,rates
    y=int(draw<u)
    return y,tape[6+arm]<rates[y][0],rates


def _message(spec,t,arm,y,tape):
    typ=spec.delivery
    if typ=="immediate":
        return dict(day=t+1,y=y,sources=[t],hint=t)
    lag=1+tape[8]*MAX_DELAY//N
    if typ=="reverse":
        # Outcome-dependent latency, even with correct report signs.
        lag=1+int(tape[8]>=3072) if y==arm else 5-int(tape[8]>=3072)
    s=t+lag
    options=[d for d in range(max(0,s-MAX_DELAY),s) if d!=t]
    options.sort(key=lambda d:(tape[13+s-1-d],d))
    n=2+tape[9]*3//N if typ=="dense" else tape[9]*5//N
    alternatives=options[:n]
    cue=None
    if tape[10]>=896:
        reliability={"dense":384,"mixed":2688,"reverse":192}[typ]
        cue=t if not alternatives or tape[11]<reliability else alternatives[tape[12]*len(alternatives)//N]
    return dict(day=s,y=y,sources=sorted(alternatives+[t]),hint=cue)


def _make(job):
    spec,key,level=job.spec,job.key,job.level
    person=_tape(key,QUERY+1)
    schedule=[_means(spec,person,t,level) for t in range(QUERY+1)]
    history=[]
    private=[]
    messages=[]
    for t in range(QUERY):
        tape=_tape(key,t)
        p=1024+256*((t//13+person[9]+tape[1]%5)%9)
        action=int(tape[2]<p)
        permit=_permission(spec,person,t,tape)
        q=job.budget if permit else 0.
        checked=tape[3]<N*q
        outcomes=tuple(_potential(spec,person,t,a,level,schedule[t][a],tape) for a in (0,1))
        y,sent,_=outcomes[action]
        history.append(dict(day=t,authorized=True,p=p/N,action=action,can_verify=permit,q=q,
                            verified=y if checked else None))
        notice=_message(spec,t,action,y,tape) if sent else None
        if sent and notice["day"]<=QUERY:
            order=sha256(b"r33/order/"+key+t.to_bytes(2,"big")).digest()
            messages.append((notice["day"],order,t,notice))
        private.append((outcomes,notice))
    messages.sort()
    obs=dict(query=QUERY,max_delay=MAX_DELAY,drift=spec.drift/N,r_min=spec.lower/N,r_max=spec.upper/N,
             days=history,reports=[record for _,_,_,record in messages])
    secret=dict(schedule=schedule,events=private,origins=[t for _,_,t,_ in messages])
    return obs,secret


def _metadata(job,obs,secret):
    a,b=secret["schedule"][-1]
    return dict(uid=job.person,cluster=job.cluster,scene=job.scene,valid=job.spec.valid,budget=job.budget,
                u0=a/N,u1=b/N,delta=(b-a)/N,n_eligible=sum(d["can_verify"] for d in obs["days"]),
                n_verified=sum(d["verified"] is not None for d in obs["days"]),n_reports=len(obs["reports"]))


def _observations(split,preregistered=False):
    for job in _tickets(split,preregistered):
        obs,secret=_make(job)
        yield _metadata(job,obs,secret),obs
