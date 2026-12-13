"""R19X prefix-only controls for session and position effects. Standard library only."""
from __future__ import annotations

from collections import deque
from math import sqrt

Pair = tuple[int,int]
Cue = tuple[bool,tuple[int,...],int|None]
Observation = tuple[tuple[Pair,...],tuple[Cue,...]]
N = 16  # signed action, response, intercept, five action positions, eight cue ordinals
PHYSICAL = tuple(range(3,8))
ORDINAL = tuple(range(8,16))
EPS = 1e-10
WINDOW = 21
KEYS = ("r19x_raw","r19x_day","r19x_position","r19x_twoway",
        "r19x_cue","r19x_both","r19x_recent")


def _blank():
    return [[0.]*N for _ in range(N)]


def _rows(moves,cues,context):
    """One weighted observation per reaction per context. Never split into independent outcomes."""
    rows = []
    for j,(ok,eligible,hint) in enumerate(cues):
        base = (120 if hint is None else 60)//len(eligible)
        masses = [(i,base+60*int(i==hint)) for i in eligible if moves[i][0]==context]
        total = sum(v for _,v in masses)
        if not total:
            continue
        features = [0.]*N
        features[0] = sum((2*moves[i][1]-1)*w for i,w in masses)/total
        features[1] = 1. if ok else -1.
        features[2] = features[8+j] = 1.
        for i,w in masses:
            features[3+i] = w/total
        rows.append((total,features))
    denominator = max(120,sum(w for w,_ in rows))
    return [(w/denominator,row) for w,row in rows]


def _matrices(rows):
    gram = _blank()
    for weight,f in rows:
        nonzero = [(i,v) for i,v in enumerate(f) if v]
        for i,x in nonzero:
            for j,y in nonzero:
                gram[i][j] += weight*x*y
    centered = _blank()
    if len(rows)>1:
        n = gram[2][2]
        active = [j for j in range(N) if gram[j][j]>0]
        for i in active:
            for j in active:
                centered[i][j] = gram[i][j]-gram[i][2]*gram[2][j]/n
    return gram,centered


def _add(to,m,sign=1.):
    for a,b in zip(to,m):
        for j,v in enumerate(b):
            if v:
                a[j] += sign*v


def _partial(matrix,indices):
    """Rank-revealing Schur complement. No ridge or invented support for a missing contrast."""
    if not indices:
        info,cross = matrix[0][:2]
    else:
        active = [0,1]+[i for i in indices if matrix[i][i]>EPS]
        temp = {k:matrix[k][:] for k in active}
        while len(active)>2:
            pivot = max(active[2:],key=lambda j:temp[j][j])
            v = temp[pivot]
            if v[pivot]<=EPS:
                break
            active.remove(pivot)
            for i in active:
                line = temp[i]
                scale = line[pivot]/v[pivot]
                if scale:
                    for j in active:
                        line[j] -= scale*v[j]
        info,cross = temp[0][:2]
    if info<=EPS:
        return 0.,0.
    strength = cross/sqrt(1+info)
    return (0. if abs(strength)<=1e-12 else strength),info


class _Context:
    def __init__(self):
        self.full = _blank()
        self.centered = _blank()
        self.recent = _blank()
        self.tail = deque()

    def now(self):
        return (_partial(self.full,()),_partial(self.centered,()),
                _partial(self.full,PHYSICAL),_partial(self.centered,PHYSICAL),
                _partial(self.centered,ORDINAL),_partial(self.centered,PHYSICAL+ORDINAL),
                _partial(self.recent,PHYSICAL))

    def observe(self,rows):
        whole,centered = _matrices(rows)
        _add(self.full,whole)
        _add(self.centered,centered)
        _add(self.recent,centered)
        self.tail.append(centered)
        if len(self.tail)>WINDOW:
            _add(self.recent,self.tail.popleft(),-1.)


def measure(observed: tuple[Observation,...]):
    """One-pass return (predictions, signed strengths, residual action information)."""
    selected,signals,info = ({key:[] for key in KEYS} for _ in range(3))
    contexts = (_Context(),_Context())
    for observation in observed:
        # Commit both predictions before unpacking the current observation.
        for name,(a,u),(b,v) in zip(KEYS,contexts[0].now(),contexts[1].now(),strict=True):
            selected[name].append((int(a>0),int(b>0)))
            signals[name].append((a,b))
            info[name].append((u,v))
        moves,cues = observation
        for j,ctx in enumerate(contexts):
            ctx.observe(_rows(moves,cues,j))
    return selected,signals,info


def predict(observed: tuple[Observation,...]) -> dict[str,list[Pair]]:
    return measure(observed)[0]


def evidence(observed: tuple[Observation,...]) -> dict[str,list[tuple[float,float]]]:
    return measure(observed)[1]


def information(observed: tuple[Observation,...]) -> dict[str,list[tuple[float,float]]]:
    return measure(observed)[2]
