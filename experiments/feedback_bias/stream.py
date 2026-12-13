"""R17X synthetic logs. No model inputs, no disk reads, and no sampling on import."""
from __future__ import annotations

from hashlib import sha256
from math import exp
from typing import Iterator

VERSION = "echo/independent-overlap/v1"
Move = tuple[int,int]
Cue = tuple[bool,tuple[int,...],int|None]
Day = tuple[tuple[Move,...],tuple[Cue,...],tuple[int,int]]
User = tuple[str,str,tuple[Day,...]]


def _hash(label):
    return sha256((VERSION+"/"+label).encode("ascii")).digest()


class _Draw:
    def __init__(self, label):
        self.key = _hash(label)
        self.count = 0

    def random(self):
        digest = sha256(self.key+self.count.to_bytes(4,"big")).digest()
        self.count += 1
        return (int.from_bytes(digest[:8],"big") >> 11)*2**-53

    def bit(self,p=.5):
        return int(self.random()<p)

    def sign(self):
        return 2*self.bit()-1

    def between(self,left,right):
        if left>right:
            raise ValueError("Empty interval")
        return left+int((right-left+1)*self.random())


def _prob(v):
    return 1/(1+exp(-v))


def _states(tag,n,key):
    rng = _Draw(key+"/preference")
    pair = [rng.bit(),rng.bit()]
    axis = rng.bit()
    if tag=="D2":
        onset = rng.between(17,25)
    elif tag=="X3":
        onset = rng.between(21,35)
    else:
        onset = None
    for d in range(n):
        if d==onset:
            pair[axis] ^= 1
        yield tuple(pair)


def _blocks(n,rng):
    s = rng.sign()
    left = 0
    for d in range(n):
        if not left:
            if d:
                s = -s
            left = rng.between(3,8)
        yield s
        left -= 1


def _daily_conditions(tag,n,key):
    if tag.startswith("D"):
        rng = _Draw(key+"/dev-weather")
        state = rng.sign()
        for d in range(n):
            if d and rng.bit(.22):
                state = -state
            yield (state,state)
    else:
        a = _blocks(n,_Draw(key+"/episode-a"))
        b = _blocks(n,_Draw(key+"/episode-b"))
        for x,y in zip(a,b,strict=True):
            yield (x,y if tag=="X4" else x)


def _logging(tag,day,key,condition,orientation,fixed):
    """Exogenous behavior. The unrecorded return values never enter the public log."""
    rng = _Draw(key+"/moves/"+str(day))
    if tag=="D0":
        act = rng.bit()
        return ((0,act),(1,1-act),(0,1-act),(1,act)),(0,0,0,0)
    if tag=="D1":
        seq = [day%2]*5
    elif tag=="D3":
        seq = [rng.bit()]*rng.between(1,4)
    elif tag.startswith("D"):
        seq = [rng.bit() for _ in range(rng.between(3,5))]
    else:
        # Both topics typically occur in a session. The last few moves can revisit either.
        first = rng.bit()
        seq = [first,1-first] + [rng.bit() for _ in range(rng.between(1,3))]
    # Public logging policies can vary across days without depending on response potential.
    by_day = (rng.bit(),rng.bit())
    by_block = _Draw(key+"/calendar/"+str(day//3))
    random_block = (by_block.bit(),by_block.bit())
    change = rng.between(1,len(seq)-1) if len(seq)>1 else 1
    phase = rng.sign()
    records,pressures = [],[]
    for i,c in enumerate(seq):
        mood = condition[c]
        moment = phase if i<change else -phase
        if tag=="D3":
            a = by_day[c]
        elif tag=="X0":
            a = fixed[c] if rng.bit(.63) else 1-fixed[c]
        elif tag=="X5":
            a = random_block[c]
        elif tag=="X6":
            a = fixed[c]
        elif tag=="X7":
            a = rng.bit(.5 + .36*orientation*moment)
        else:
            gap = {"D1":.30,"D2":.25,"D4":.20,"X1":.37,"X2":.30,"X3":.28,"X4":.33}[tag]
            a = rng.bit(.5 + gap*orientation*mood)
        records.append((c,a))
        pressures.append(moment)
    return tuple(records),tuple(pressures)


def _response_logit(tag,c,a,truth,mood,phase,habit,intercept):
    """Synthetic reaction propensity, not an observed factual preference."""
    s = 2*truth[c]-1
    match = (2*a-1)*s
    if tag=="X6":
        # At the routine action the causal term is zero for *both* possible preferences.
        # At the untried alternative either sign is possible, so preference is not identified.
        return intercept + 1.4*mood + 1.5*s*(a-habit[c])
    if tag=="X7":
        return intercept + .8*mood + 1.7*phase + .80*match
    level,effect = {"D1":(1.5,.75),"D2":(1.2,1.),"D3":(1.2,1.25),"D4":(.9,.95),
                    "X0":(.12,1.9),"X1":(2.2,.95),"X2":(1.8,1.),"X3":(1.4,1.05),
                    "X4":(1.6,.95),"X5":(1.3,1.1)}[tag]
    return intercept + level*mood + effect*match


def _attach(box,arrival,ok,candidates,hint):
    if not candidates or candidates[-1]>arrival:
        raise ValueError("Reference before occurrence")
    box.append((arrival,(bool(ok),candidates,hint)))


def _delayed(i,moves,rng):
    arrival = min(len(moves)-1,i+rng.between(0,2))
    earliest = max(0,i-rng.bit())
    c = moves[i][0]
    indices = tuple(k for k in range(earliest,arrival+1) if moves[k][0]==c or abs(k-i)<=1)
    hint = None
    if rng.bit(.61):
        neighbors = [k for k in indices if abs(k-i)==1]
        if neighbors and rng.bit(.22):
            hint = neighbors[rng.between(0,len(neighbors)-1)]
        else:
            hint = i
    return arrival,indices,hint


def _feedback(tag,moves,truth,condition,pressures,habit,intercept,rng):
    box = []
    for i,(c,a) in enumerate(moves):
        if tag=="D0":
            _attach(box,i,a==truth[c],(i,),None)
            continue
        rate = {"D1":.90,"D2":.76,"D3":.90,"D4":.55,"X0":.92,"X1":.94,
                "X2":.80,"X3":.87,"X4":.91,"X5":.84,"X6":.85,"X7":.90}[tag]
        if not rng.bit(rate):
            continue
        p = _prob(_response_logit(tag,c,a,truth,condition[c],pressures[i],habit,intercept))
        approval = rng.bit(p)
        if tag in ("D2","D4","X2"):
            time,eligible,hint = _delayed(i,moves,rng)
        else:
            time,eligible,hint = i,(i,),None
        _attach(box,time,approval,eligible,hint)
    if tag in ("D4","X2","X7") and rng.bit(.64):
        # Several pieces of an acknowledgment can carry the same unrelated emotion.
        # These are not independent, and no support action is their true referent.
        positive = rng.bit(_prob(.65+1.35*condition[0]))
        end = rng.between(0,len(moves)-1)
        visible = tuple(range(max(0,end-rng.between(0,2)),end+1))
        for _ in range(rng.between(1,3)):
            _attach(box,end,positive,visible,end if rng.bit(.35) else None)
    return tuple(s for _,s in sorted(box,key=lambda entry:entry[0]))


def _check(day):
    moves,cues,truth = day
    if type(day) is not tuple or type(moves) is not tuple or type(cues) is not tuple:
        raise ValueError("Day containers must be tuples")
    if not 1<=len(moves)<=5 or len(cues)>8:
        raise ValueError("Event count outside contract")
    for pair in moves+(truth,):
        if type(pair) is not tuple or len(pair)!=2 or any(type(z) is not int or z not in (0,1) for z in pair):
            raise ValueError("Expected two integer bits")
    for cue in cues:
        ok,eligible,hint = cue
        if (type(cue) is not tuple or type(ok) is not bool or type(eligible) is not tuple or
                not eligible or any(type(i) is not int or not 0<=i<len(moves) for i in eligible) or
                tuple(sorted(set(eligible)))!=eligible or
                (hint is not None and (type(hint) is not int or hint not in eligible))):
            raise ValueError("Malformed reaction")
    return day


def _person(tag,n,key):
    rng = _Draw(key+"/operator")
    orientation = rng.sign()
    habit = (rng.bit(),rng.bit())
    intercept = 0 if tag.startswith("D") else .35*_Draw(key+"/affect").sign()
    states = _states(tag,n,key)
    conditions = _daily_conditions(tag,n,key)
    timeline = []
    for d,(truth,mood) in enumerate(zip(states,conditions,strict=True)):
        moves,pressures = _logging(tag,d,key,mood,orientation,habit)
        cues = _feedback(tag,moves,truth,mood,pressures,habit,intercept,_Draw(key+"/reaction/"+str(d)))
        timeline.append(_check((moves,cues,truth)))
    if len(timeline)!=n:
        raise ValueError("Incomplete trajectory")
    return tuple(timeline)


def users(split: str) -> Iterator[User]:
    """The first two fields and each day’s third field are for evaluation only."""
    if split=="dev":
        prefix,groups,per_group,n = "D",5,8,42
    elif split=="ood":
        prefix,groups,per_group,n = "X",8,24,56
    else:
        raise ValueError("Expected dev or ood")
    roster = []
    for index in range(groups):
        tag = prefix+str(index)
        for j in range(per_group):
            key = split+"/"+tag+"/"+str(j)
            roster.append((_hash("alias/"+key).hex()[:24],tag,key))
    if len({uid for uid,_,_ in roster})!=groups*per_group:
        raise ValueError("Identifier collision")
    for uid,tag,key in sorted(roster):
        yield uid,tag,_person(tag,n,key)
