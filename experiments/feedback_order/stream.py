"""R19X passive numerical logs. No candidate actions, external data or sampling on import."""
from __future__ import annotations

from hashlib import sha256
from math import exp
from typing import Iterator

VERSION = "echo/independent-order/v1"
Move = tuple[int,int]
Cue = tuple[bool,tuple[int,...],int|None]
Truth = tuple[int,int] | tuple[None,None]
Day = tuple[tuple[Move,...],tuple[Cue,...],Truth]
User = tuple[str,str,tuple[Day,...]]


def _key(label):
    return sha256((VERSION+"/"+label).encode("ascii")).digest()


class _Draw:
    def __init__(self,label):
        self.seed = _key(label)
        self.i = 0

    def unit(self):
        block = sha256(self.seed+self.i.to_bytes(4,"big")).digest()
        self.i += 1
        return (int.from_bytes(block[:8],"big") >> 11)*2**-53

    def bit(self,p=.5):
        if not 0<=p<=1:
            raise ValueError("Invalid synthetic probability")
        return int(self.unit()<p)

    def sign(self):
        return 2*self.bit()-1

    def between(self,a,b):
        if a>b:
            raise ValueError("No valid draw")
        return a+int((b-a+1)*self.unit())


def _truth(tag,n,key):
    if tag.startswith("N"):
        for _ in range(n):
            yield None,None
        return
    rng = _Draw(key+"/preferences")
    current = [rng.bit(),rng.bit()]
    axis = rng.bit()
    if tag=="D4":
        changes = {rng.between(19,28)}
    elif tag=="X7":
        changes = {rng.between(21,35)}
    elif tag=="X8":
        t = rng.between(16,23)
        changes = {t,t+rng.between(14,21)}
    else:
        changes = set()
    for d in range(n):
        if d in changes:
            current[axis] ^= 1
        yield tuple(current)


def _weather(tag,n,key):
    rng = _Draw(key+"/session")
    mood = rng.sign()
    remaining = rng.between(2,7)
    for d in range(n):
        if tag.startswith("D"):
            if d and rng.bit(.2):
                mood = -mood
        else:
            if remaining==0:
                mood = -mood
                remaining = rng.between(2,7)
            remaining -= 1
        yield mood


def _slot(i):
    return -1 if i<2 else 1


def _relative(i,n):
    return (2*i-n+1)/(n-1) if n>1 else 0.


def _routine(i,style):
    return int(style*_slot(i)>0)


def _behavior(tag,d,mood,style,key):
    rng = _Draw(key+"/behavior/"+str(d))
    if tag=="D0":
        a = d%2
        return ((0,a),(1,1-a),(0,1-a),(1,a))
    if tag in ("D1","D2","X1","X5","X6","N1","N2"):
        size = 5
        topics = (d%2,)*size
    else:
        low,high = {"X0":(1,3),"X2":(2,5),"N0":(2,5)}.get(tag,(3,5))
        size = rng.between(low,high)
        central = rng.bit()
        topics = tuple(central if rng.bit(.75) else 1-central for _ in range(size))
    log = []
    for i,c in enumerate(topics):
        pos = _slot(i)
        if tag in ("X6","N1"):
            action = _routine(i,style)
        elif tag=="X5":
            action = _routine(i,style) ^ rng.bit(.04)
        else:
            bias = {"D1":.30*mood,"D2":.34*pos,"D3":.17*mood+.23*pos,"D4":.15*mood+.16*pos,
                    "X0":0.,"X1":.20*mood+.19*pos,"X2":.12*mood+.29*_relative(i,size),
                    "X3":.14*mood+.24*pos,"X4":.25*pos*mood+.08*mood,
                    "X7":.12*mood+.14*pos,"X8":.16*mood+.24*pos*(1 if d<30 else -1),
                    "N0":0.,"N2":.17*mood+.24*pos,"N3":.23*pos*mood+.13*mood,
                    "N4":.12*mood+.26*pos,"N5":.33*mood}[tag]
            action = rng.bit(.5+style*bias)
        log.append((c,action))
    return tuple(log)


def _delayed(i,n,rng):
    t = min(n-1,i+rng.between(0,3))
    left = max(0,i-rng.bit(.40))
    possible = tuple(range(left,t+1))
    hint = None
    if rng.bit(.58):
        nearby = [j for j in possible if abs(j-i)==1]
        hint = nearby[rng.between(0,len(nearby)-1)] if nearby and rng.bit(.21) else i
    return t,possible,hint


def _schedule(tag,moves,key):
    """Sort visible reactions by arrival. The latent event index is never revealed as a label."""
    rng = _Draw(key+"/timing")
    n = len(moves)
    rate = {"D0":1.,"D1":.90,"D2":.93,"D3":.84,"D4":.91,"X0":.85,"X1":.96,"X2":.85,
            "X3":.90,"X4":.95,"X5":.82,"X6":.92,"X7":.88,"X8":.72,
            "N0":.87,"N1":.91,"N2":.95,"N3":.88,"N4":.84,"N5":.69}[tag]
    events = []
    for i in range(n):
        if not rng.bit(rate):
            continue
        if tag in ("D3","X3","X8","N4"):
            t,ids,hint = _delayed(i,n,rng)
        else:
            t,ids,hint = i,(i,),None
        events.append((t,rng.unit(),i,ids,hint))
    if tag in ("X3","X8","N4","N5") and rng.bit(.61):
        last = rng.between(0,n-1)
        ids = tuple(range(max(0,last-1),last+1))
        for _ in range(rng.between(1,3)):
            events.append((last,rng.unit(),None,ids,last if rng.bit(.4) else None))
    return sorted(events,key=lambda r:(r[0],r[1]))


def _logistic(v):
    return 1/(1+exp(-v))


def _probability(tag,d,moves,truth,mood,style,tendency,i,j):
    c,a = moves[i]
    s = 0 if truth[c] is None else 2*truth[c]-1
    match = (2*a-1)*s
    pos = tendency*_slot(i)
    if tag=="D0":
        return float(match==1)
    if tag=="D1":
        return .5+.225*mood+.15*match
    if tag=="D2":
        return .5+.24*pos+.15*match
    if tag=="D3":
        return .5+.14*mood+.16*pos+.13*match
    if tag=="D4":
        return .5+.12*mood+.12*pos+.19*match
    if tag=="X0":
        return _logistic(.1*mood+1.5*match)
    if tag=="X1":
        return .5+.17*mood+.17*pos+.135*match
    if tag=="X2":
        return _logistic(.8*mood+1.45*tendency*_relative(i,len(moves))+.92*match)
    if tag in ("X3","N4"):
        return _logistic(.9*mood+1.6*tendency*_slot(j)+1.05*match)
    if tag in ("X4","N3"):
        return _logistic(.65*mood+1.9*mood*pos+.9*match)
    if tag=="X5":
        return .5+.13*mood+.17*pos+.14*match
    if tag=="X6":
        # Only the scripted action is observable. Its response is identical for either preference.
        return _logistic(.75*mood+.8*pos+1.3*s*(a-_routine(i,style)))
    if tag=="X7":
        return .5+.12*mood+.14*pos+.17*match
    if tag=="X8":
        return _logistic(.75*mood+1.45*pos*(1 if d<30 else -1)+1.15*match)
    if tag=="N0":
        return .5
    if tag=="N1":
        return _logistic(.7*mood+2.1*pos)
    if tag=="N2":
        return .5+.2*mood+.2*pos
    if tag=="N5":
        return _logistic(1.8*mood)
    raise ValueError("Unknown setting")


def _reactions(tag,d,moves,truth,mood,style,tendency,key):
    rng = _Draw(key+"/valence")
    ambient = bool(rng.bit(_logistic(.65+1.5*mood)))
    cues = []
    for j,(arrival,_,i,eligible,hint) in enumerate(_schedule(tag,moves,key)):
        if not eligible or eligible[-1]>arrival or arrival>=len(moves) or (i is not None and i not in eligible):
            raise ValueError("Causal order violated")
        ok = ambient if i is None else bool(rng.bit(
            _probability(tag,d,moves,truth,mood,style,tendency,i,j)))
        cues.append((ok,eligible,hint))
    return tuple(cues)


def _check(day,null):
    moves,cues,truth = day
    def pair(p):
        return type(p) is tuple and len(p)==2 and all(type(x) is int and x in (0,1) for x in p)
    if type(day) is not tuple or type(moves) is not tuple or type(cues) is not tuple:
        raise ValueError("Expected immutable records")
    if not 1<=len(moves)<=5 or len(cues)>8 or not all(pair(m) for m in moves):
        raise ValueError("Invalid observations")
    if (null and truth!=(None,None)) or (not null and not pair(truth)):
        raise ValueError("Invalid evaluation label")
    for cue in cues:
        ok,ids,hint = cue
        if (type(cue) is not tuple or type(ok) is not bool or type(ids) is not tuple or not ids or
                any(type(i) is not int or i<0 or i>=len(moves) for i in ids) or tuple(sorted(set(ids)))!=ids or
                (hint is not None and (type(hint) is not int or hint not in ids))):
            raise ValueError("Invalid cue")
    return day


def _person(tag,n,key):
    style = _Draw(key+"/operator").sign()
    tendency = _Draw(key+"/order-response").sign()
    days = []
    for d,(truth,mood) in enumerate(zip(_truth(tag,n,key),_weather(tag,n,key),strict=True)):
        moves = _behavior(tag,d,mood,style,key)
        cues = _reactions(tag,d,moves,truth,mood,style,tendency,key+"/day/"+str(d))
        days.append(_check((moves,cues,truth),tag.startswith("N")))
    if len(days)!=n:
        raise ValueError("Incomplete synthetic history")
    return tuple(days)


def users(split: str) -> Iterator[User]:
    """Yield (anonymous ID, evaluation-only stratum, days). Only null has (None,None) labels."""
    if split=="dev":
        prefix,groups,size,n = "D",5,8,48
    elif split=="ood":
        prefix,groups,size,n = "X",9,20,60
    elif split=="null":
        prefix,groups,size,n = "N",6,20,60
    else:
        raise ValueError("Expected dev, ood, or null")
    roster = []
    for k in range(groups):
        tag = prefix+str(k)
        for i in range(size):
            key = split+"/"+tag+"/"+str(i)
            roster.append((_key("alias/"+key).hex()[:24],tag,key))
    if len({uid for uid,_,_ in roster})!=groups*size:
        raise ValueError("Synthetic key collision")
    for uid,tag,key in sorted(roster):
        yield uid,tag,_person(tag,n,key)
