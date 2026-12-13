"""Reproduce development forecasts without the original update formulas or recurrence code."""
from __future__ import annotations

from fractions import Fraction
from hashlib import sha256
from itertools import combinations, product
import json
from math import exp, fsum, log, prod
from pathlib import Path

import stream

LOCK = "9c1df82d9e9ebaf48536cf4b5387843049518ba1e0e4049a4265cdb0e3891bed"
NAMES = ("r17x_raw","r17x_arm","r17x_day","r17x_day_all","r17x_nohint","r17x_gls","r17x_joint")
OPTIONS = list(product([0,1],repeat=2))


def integer_vote(x):
    return int(x>1e-12)


def expanded(moves,cues,ignore=False):
    records = []
    for ok,indices,pointer in cues:
        h = None if ignore else pointer
        weights = [Fraction(1,len(indices)) if h is None else
                   Fraction(1,len(indices)*2) + Fraction(int(h==i),2) for i in indices]
        records.append([(moves[i],val,1 if ok else -1) for i,val in zip(indices,weights)])
    return records


def day(records,c):
    # Weighted action-reaction observations, with integer signs -1 and +1.
    data = [(2*a-1,y,w) for row in records for (ctx,a),w,y in row if ctx==c]
    def centered(points):
        n = sum(w for x,y,w in points)
        if not n:
            return 0
        left = sum(x*w for x,y,w in points)/n
        right = sum(y*w for x,y,w in points)/n
        return sum(w*(x-left)*(y-right) for x,y,w in points)
    arms = []
    for action in (-1,1):
        count = sum(w for x,y,w in data if x==action)
        hits = sum(w*y for x,y,w in data if x==action)
        arms += [count,hits]
    return [*arms,sum(x*y*w for x,y,w in data),centered(data),centered(data+[(0,0,Fraction(1))])]


def condition(rows,theta):
    # Evaluate actual Bernoulli probabilities with a nonzero common intercept.
    prob = []
    for row in rows:
        mass = sum(w for (c,a),w,_ in row if theta[c]==a)
        z = .45+log(2)*(2*float(mass)-1)
        prob.append(1/(1+exp(-z)))
    positive = [i for i,row in enumerate(rows) if row[0][2]>0]
    def chance(ix):
        return prod(v if j in ix else 1-v for j,v in enumerate(prob))
    return chance(positive)/fsum(chance(ix) for ix in combinations(range(len(rows)),len(positive)))


def independent(observed):
    votes = {k:[] for k in NAMES}
    sequence = [[],[]]
    prob = {h:.25 for h in OPTIONS}
    for t,(moves,cues) in enumerate(observed):
        for k in NAMES:
            votes[k].append([])
        for c in range(2):
            values = sequence[c]
            def score(ix):
                return fsum(float(z[ix])*2**(-(t-1-j)/14) for j,z in enumerate(values))
            a,b = score(0),score(2)
            difference = score(3)/b - score(1)/a if min(a,b)>1e-12 else 0.
            readings = (score(4),difference,score(5),sum(z[5] for z in values),score(7),score(6),
                        sum(v for h,v in prob.items() if h[c])-.5)
            for key,x in zip(NAMES,readings,strict=True):
                votes[key][-1].append(integer_vote(x))
        records = expanded(moves,cues)
        no_hint = expanded(moves,cues,True)
        for c in range(2):
            sequence[c].append(day(records,c)+[day(no_hint,c)[5]])
        w = {h:v*condition(records,h) for h,v in prob.items()}
        norm = sum(w.values())
        prob = {h:sum(v*prod((27/28 if p==q else 1/28) for p,q in zip(g,h))
                      for g,v in w.items())/norm for h in OPTIONS}
    votes.update(listen=[[0,0]]*len(observed),clarify=[[1,1]]*len(observed))
    return votes


def main():
    data = Path(__file__).with_name("dev_receipt.json").read_text(encoding="utf8").encode()
    if sha256(data).hexdigest()!=LOCK:
        raise ValueError("Receipts differ")
    ref = json.loads(data)
    forecasts = []
    checks = 0
    for _,_,days in stream.users("dev"):
        public = tuple((moves,cues) for moves,cues,_ in days)
        forecast = independent(public)
        forecasts.append(forecast)
        checks += len(NAMES)*len(days)*2
    raw = (json.dumps(forecasts,sort_keys=True,separators=(",",":"))+"\n").encode()
    if sha256(raw).hexdigest()!=ref["predict_digest"]:
        raise ValueError("Alternative development predictions differ")
    print("Independent probability enumeration and expanded exact votes verified",checks,"binary decisions")


if __name__=="__main__":
    main()
