"""Independent row-based development replay using weighted Gram-Schmidt orthogonalization."""
from __future__ import annotations

from hashlib import sha256
import json
from math import fsum,sqrt
from pathlib import Path

import stream

LOCK = "4567340fded824bb3e0ca46b1cbf3d7e2c1048f0d685740515a9ee192efdf371"
NAMES = ("r19x_raw","r19x_day","r19x_position","r19x_twoway","r19x_cue","r19x_both","r19x_recent")


def records(moves,feedback,context):
    out = []
    for index,(positive,candidates,reference) in enumerate(feedback):
        weight = [0.]*5
        for i in candidates:
            if moves[i][0]==context:
                weight[i] += (1 if reference is None else .5)/len(candidates)
                if reference==i:
                    weight[i] += .5
        q = fsum(weight)
        if q==0:
            continue
        probs = [v/q for v in weight]
        x = fsum((2*a-1)*probs[i] for i,(_,a) in enumerate(moves))
        y = 1 if positive else -1
        out.append((q,[x,y,*probs,*[float(i==index) for i in range(8)]]))
    cols = list(zip(*(row for _,row in out)))
    total = fsum(w for w,_ in out)
    means = [fsum(out[i][0]*v for i,v in enumerate(col))/total for col in cols]
    raw,center = [],[]
    for mass,row in out:
        scale = sqrt(mass/max(total,1.))
        raw.append([x*scale for x in row])
        center.append([(x-u)*scale for x,u in zip(row,means)])
    return raw,center


def dot(a,b):
    return fsum(x*y for x,y in zip(a,b))


def residual(v,basis):
    out = list(v)
    for b in basis:
        mass = dot(out,b)
        if mass:
            out = [x-mass*y for x,y in zip(out,b)]
    return out


def fit(rows,controls):
    if not rows:
        return 0.,0.
    cols = list(zip(*rows))
    basis = []
    for j in reversed(controls):
        v = residual(cols[j],basis)
        size = dot(v,v)
        if size>1e-10:
            scale = 1/sqrt(size)
            basis.append([x*scale for x in v])
    projected = residual(cols[0],basis)
    mass = dot(projected,projected)
    if mass<=1e-10:
        return 0.,0.
    signal = dot(projected,cols[1])/sqrt(1+mass)
    return (signal if abs(signal)>1e-12 else 0.),mass


def trajectory(observations,context):
    raw,day,blocks = [],[],[]
    action = tuple(range(2,7))
    cue = tuple(range(7,15))
    rows = []
    for moves,cues in observations:
        recent = [r for block in blocks[-21:] for r in block]
        rows.append((fit(raw,()),fit(day,()),fit(raw,action),fit(day,action),
                     fit(day,cue),fit(day,action+cue),fit(recent,action)))
        r,d = records(moves,cues,context)
        raw.extend(r)
        day.extend(d)
        blocks.append(d)
    return rows


def digest(value):
    return sha256((json.dumps(value,sort_keys=True,separators=(",",":"))+"\n").encode()).hexdigest()


def main():
    raw = Path(__file__).with_name("dev_receipt.json").read_text(encoding="utf8").encode()
    if sha256(raw).hexdigest()!=LOCK:
        raise ValueError("Changed developer receipt")
    ref = json.loads(raw)
    numbers,guesses = [],[]
    count = 0
    for _,_,days in stream.users("dev"):
        visible = tuple((moves,cues) for moves,cues,_ in days)
        runs = [trajectory(visible,c) for c in (0,1)]
        predicted = {k:[] for k in NAMES}
        values = [{k:[] for k in NAMES} for _ in range(2)]
        for first,second in zip(*runs,strict=True):
            for k,x,y in zip(NAMES,first,second,strict=True):
                predicted[k].append((int(x[0]>0),int(y[0]>0)))
                for j in (0,1):
                    values[j][k].append((round(x[j],8),round(y[j],8)))
                count += 2
        guesses.append(predicted)
        numbers.extend(values)
    if digest(guesses)!=ref["predict_digest"]:
        raise ValueError("Independent predictions differ")
    if digest(numbers)!=ref["rounded_signal_digest"]:
        raise ValueError("Residual information or signed evidence differs at eight decimals")
    print("Orthogonalization replay verified",count,"actions and",2*count,"measurements")


if __name__=="__main__":
    main()
