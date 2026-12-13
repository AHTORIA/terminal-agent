"""Fixed passive, fully synthetic feedback streams. Importing this module emits no data."""
from __future__ import annotations

from hashlib import sha256
from typing import Iterator

Move = tuple[int, int]
Cue = tuple[bool, tuple[int, ...], int | None]
Pair = tuple[int, int]
Day = tuple[tuple[Move, ...], tuple[Cue, ...], Pair]
User = tuple[str, str, tuple[Day, ...]]
VERSION = "echo/independent-feedback/v1"


def _key(s: str) -> bytes:
    return sha256((VERSION + "/" + s).encode("ascii")).digest()


class _Draw:
    """Domain-separated deterministic uniform draws, independent of Python's global RNG."""
    def __init__(self, channel: str):
        self.key = _key(channel)
        self.n = 0

    def u(self) -> float:
        block = sha256(self.key + self.n.to_bytes(8, "big")).digest()
        self.n += 1
        return (int.from_bytes(block[:8], "big") >> 11) * 2**-53

    def bit(self, p=.5):
        return int(self.u() < p)

    def between(self, low, high):
        if low > high:
            raise ValueError("Empty draw")
        return low + int(self.u()*(high-low+1))


def _states(tag, days, rng):
    initial = (rng.bit(), rng.bit())
    axis = rng.bit()
    if tag == "D2":
        events = {rng.between(12, 20)}
    elif tag == "X1":
        start = rng.between(14, 22)
        events = {start, start + rng.between(14, 20)}
    elif tag == "X3":
        events = {rng.between(20, 36)}
    elif tag == "X4":
        events = {d for d in range(1, days) if rng.bit(.025)}
    else:
        events = set()
    state = list(initial)
    for d in range(days):
        if d in events:
            state[axis] ^= 1
        yield tuple(state)


def _moves(tag, days, rng):
    """An external logging process. It has no state, policy, or feedback input."""
    start = rng.bit()
    routine = (rng.bit(), rng.bit())
    for d in range(days):
        if tag == "D0":
            yield (((start+d) % 2, rng.bit()),)
            continue
        lo, hi = {"D1": (2,4), "D2": (1,3), "X0": (2,4), "X2": (3,5),
                  "X3": (3,5)}.get(tag, (2,5))
        n = rng.between(lo,hi)
        if tag.startswith("D"):
            yield tuple((rng.bit(),rng.bit()) for _ in range(n))
            continue
        # Multi-day topics affect which actions are observed, independently of latent preferences.
        dominant = (start + d//7) % 2
        ctx = dominant if rng.bit(.70) else 1-dominant
        log = []
        for i in range(n):
            if i and rng.bit(.75 if tag == "X3" else .32):
                ctx ^= 1
            action = routine[ctx] if rng.bit(.68) else 1-routine[ctx]
            log.append((ctx, action))
        yield tuple(log)


def _hint(rng, target, eligible, present, mistaken):
    if not rng.bit(present):
        return None
    if len(eligible) == 1 or not rng.bit(mistaken):
        return target
    nearby = [i for i in (target-1, target+1) if i in eligible]
    return nearby[rng.between(0,len(nearby)-1)] if nearby else None


def _eligible(index, arrival, width):
    return tuple(range(min(index,max(0,arrival+1-width)),arrival+1))


def _append(box, t, approval, eligible, hint, repeat=False):
    if not eligible or max(eligible)>t:
        raise ValueError("Unobserved action in cue")
    row = (t,(bool(approval), tuple(eligible), hint))
    box.append(row)
    if repeat:
        box.append(row)


def _direct(rng, moves, preference, settings, box):
    rate, noise, delay, hinted, mistaken = settings
    for i,(ctx,act) in enumerate(moves):
        if not rng.bit(rate):
            continue
        t = min(i+rng.between(0,delay),len(moves)-1)
        candidates = _eligible(i,t,rng.between(1,3))
        approval = (preference[ctx] == act) ^ bool(rng.bit(noise))
        hint = _hint(rng,i,candidates,hinted,mistaken)
        _append(box,t,approval,candidates,hint)


def _ambient(rng, moves, count, positive, box):
    """Plausible local reference windows, but no underlying support-action referent."""
    for _ in range(count):
        t = rng.between(0,len(moves)-1)
        candidates = _eligible(t,t,rng.between(1,4))
        hint = t if rng.bit(.42) else None
        _append(box,t,rng.bit(positive),candidates,hint)


def _session(tag, moves, preference, rng, mood):
    box = []
    end = len(moves)-1
    if tag == "D0":
        c,a = moves[0]
        _append(box,0,a == preference[c],(0,),None)
    elif tag == "D1":
        _direct(rng,moves,preference,(.50,.18,2,.45,.20),box)
    elif tag == "D2":
        _direct(rng,moves,preference,(.62,.08,1,.25,.05),box)
    elif tag == "D3":
        _direct(rng,moves,preference,(.28,.18,2,.35,.18),box)
        _ambient(rng,moves,rng.bit(.45)+rng.bit(.45),.74,box)
    elif tag == "X0":
        # Simple, direct reactions, but mismatches are more likely to be voiced.
        for i,(c,a) in enumerate(moves):
            match = a == preference[c]
            if rng.bit(.50 if match else .74):
                _append(box,i,match ^ bool(rng.bit(.06)),(i,),None)
    elif tag == "X1":
        # A response to the last action on each thread can be repeated in a second clause.
        for c in (0,1):
            positions = [i for i,(context,_) in enumerate(moves) if context == c]
            if positions and rng.bit(.78):
                i = positions[-1]
                ok = (moves[i][1] == preference[c]) ^ bool(rng.bit(.14))
                targets = tuple(positions[-3:])
                _append(box,end,ok,targets,_hint(rng,i,targets,.58,.16),repeat=rng.bit(.55))
    elif tag == "X2":
        # Collective appraisal of consecutive actions. No unique hidden target is assumed.
        start = 0
        for t in range(len(moves)):
            if t < end and not rng.bit(.23):
                continue
            members = tuple(range(start,t+1))
            share = sum(preference[c] == a for c,a in moves[start:t+1])/len(members)
            _append(box,t,rng.bit(.12+.76*share),members,t if rng.bit(.50) else None)
            start = t+1
    elif tag == "X3":
        # Reopened topic. Its older anchor can be confused with an adjacent action.
        for i,(c,a) in enumerate(moves[:-1]):
            if not rng.bit(.55):
                continue
            t = min(end,i+rng.between(1,3))
            links = tuple(j for j in range(i,t+1) if moves[j][0] == c or j == i+1)
            ok = (a == preference[c]) ^ bool(rng.bit(.10))
            _append(box,t,ok,links,_hint(rng,i,links,.72,.28))
    elif tag == "X4":
        # Some days there is no reaction. On expressive days the background is correlated.
        if rng.bit(.74):
            _direct(rng,moves,preference,(.23,.10,2,.56,.16),box)
            _ambient(rng,moves,rng.between(1,3),.85 if mood else .20,box)
    elif tag == "X5":
        # Information-null control. No state or support match affects feedback.
        _ambient(rng,moves,rng.between(0,5),.82 if mood else .18,box)
    else:
        raise ValueError("Unknown synthetic scenario")
    # Python's stable sort preserves generation order for multiple clauses at one boundary.
    return tuple(signal for _,signal in sorted(box,key=lambda x:x[0]))


def _check(day):
    moves, cues, truth = day
    def binary(x):
        return type(x) is int and x in (0,1)
    if (type(day) is not tuple or type(moves) is not tuple or type(cues) is not tuple or
            not 1 <= len(moves) <= 5 or len(cues)>8 or
            any(type(p) is not tuple or len(p)!=2 or not all(map(binary,p)) for p in moves+(truth,))):
        raise ValueError("Invalid day")
    for cue in cues:
        approve, eligible, hinted = cue
        if (type(cue) is not tuple or type(approve) is not bool or type(eligible) is not tuple or
                not eligible or eligible != tuple(sorted(set(eligible))) or
                any(type(i) is not int or not 0 <= i < len(moves) for i in eligible) or
                (hinted is not None and (type(hinted) is not int or hinted not in eligible))):
            raise ValueError("Invalid cue")
    return day


def _person(tag, count, key):
    latent = _states(tag,count,_Draw(key+"/state"))
    observed = _moves(tag,count,_Draw(key+"/behavior"))
    weather = _Draw(key+"/weather")
    mood = weather.bit()
    days = []
    for d,(moves,truth) in enumerate(zip(observed,latent,strict=True)):
        mood ^= weather.bit(.18)
        rng = _Draw(key+"/reaction/"+str(d))
        cues = _session(tag,moves,truth,rng,mood)
        days.append(_check((moves,cues,truth)))
    if len(days) != count:
        raise ValueError("Invalid length")
    return tuple(days)


def users(split: str) -> Iterator[User]:
    """Yield immutable (pseudonym, evaluation-only stratum, days). Never give truth to a policy."""
    if split == "dev":
        prefix, groups, size, days = "D", 4, 8, 32
    elif split == "ood":
        prefix, groups, size, days = "X", 6, 25, 56
    else:
        raise ValueError("Expected dev or ood")
    roster = []
    for group in range(groups):
        tag = prefix + str(group)
        for ordinal in range(size):
            key = split+"/"+tag+"/"+str(ordinal)
            roster.append((_key("alias/"+key).hex()[:24],tag,key))
    if len({uid for uid,_,_ in roster}) != groups*size:
        raise ValueError("Alias collision")
    for uid,tag,key in sorted(roster):
        yield uid,tag,_person(tag,days,key)
