"""Predeclared comparisons. Each sampling unit contains a person's two contexts and entire history."""
from __future__ import annotations
from collections import Counter
from hashlib import sha256
from math import isfinite
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import panel

SEED=13371321
BOOT=20000
MC=100000
# (name, left, right, split, outcome, preferred sign, extra interval gates)
# All gate bounds use left minus right, in proportions rather than percentage points.
# null denotes the all-no-preference world. Cross is ever reaching the log-wealth boundary.
CLAIMS=(
    ("K1","k0","k_raw0","target","accuracy",1,()),
    ("K2","k0","r21x_ridge","target","accuracy",1,()),
    ("K3","k1","matched_k0","target","accuracy",1,
     (("target","harm",None,.005),("target","change",-.0075,.0075),
      ("null","coverage",None,.03))),
    ("K4","k1","matched_k_withdraw1","target","accuracy",1,
     (("target","harm",None,.005),("target","change",-.0075,.0075),
      ("null","coverage",None,.03))),
    ("K5","adv_paired","k1","target","recovery",1,(("target","retain",-.03,None),)),
    ("K6","adv_retire","adv_paired","target","recovery",1,(("target","harm",None,.01),)),
    ("K7","k1","k_raw1","null","cross",-1,(("target","cross",-.10,None),)),
    ("K8","k1","k0","target","harm",-1,(("target","accuracy",-.03,None),)),
)


def holm(raw):
    """Step-down adjusted p values in the original order."""
    adjusted=[0.]*len(raw)
    prev=0.
    for i,k in enumerate(sorted(range(len(raw)),key=raw.__getitem__)):
        if not 0<=raw[k]<=1:
            raise ValueError("Invalid p value")
        prev=min(1.,max(prev,(len(raw)-i)*raw[k]))
        adjusted[k]=prev
    return adjusted


def generator(key):
    token=int.from_bytes(sha256(key.encode()).digest()[:8],"big")
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence((SEED,token))))


def signflip(deltas,key,mc=MC):
    """Two-sided paired swap under within-person exchangeability, including ties."""
    d=np.asarray([x for x in deltas if x!=0],dtype=np.float64)
    threshold=abs(d.sum())-1e-12
    m=len(d)
    if m<=16:
        n=1<<m
        code=np.arange(n,dtype=np.int64)[:,None]
        sums=(d*(2*((code>>np.arange(m))&1)-1)).sum(axis=1)
        return dict(p=float(np.count_nonzero(abs(sums)>=threshold)/n),exact=True,draws=n,nonzero=m)
    rng=generator("paired."+key)
    extreme=0
    for start in range(0,mc,1024):
        signs=rng.integers(2,size=(min(1024,mc-start),m),dtype=np.int8)*2-1
        extreme+=int(np.count_nonzero(abs((signs*d).sum(axis=1))>=threshold))
    return dict(p=(extreme+1)/(mc+1),exact=False,draws=mc,nonzero=m)


def compare(rows,left,right,metric,*,key,primary=False,bootstrap=BOOT,mc=MC):
    if len({r["actor"] for r in rows})!=len(rows):
        raise ValueError("Duplicate subject")
    differences={}
    for row in rows:
        a=panel.metrics(row,left)[metric]
        b=panel.metrics(row,right)[metric]
        if (a is None)!=(b is None):
            raise ValueError("Unequal denominator support")
        if a is not None:
            if not isfinite(a-b):
                raise ValueError("Nonfinite measurement")
            differences.setdefault(row["scene"],[]).append((row["actor"],a,b))
    subgroups={scene:np.array([(a,b) for actor,a,b in sorted(ls)],dtype=np.float64)
               for scene,ls in sorted(differences.items())}
    if not subgroups:
        return dict(people=0,paired=None,low=None,high=None)
    ab=np.vstack(list(subgroups.values()))
    d=ab[:,0]-ab[:,1]
    resamples=np.zeros(bootstrap)
    rng=generator("bootstrap."+key)
    per_scene={}
    for scene,pairs in subgroups.items():
        local=pairs[:,0]-pairs[:,1]
        idx=rng.integers(len(local),size=(bootstrap,len(local)))
        resamples+=local[idx].sum(axis=1)
        per_scene[scene]=dict(n=len(local),paired=float(local.mean()))
    low,high=np.quantile(resamples/len(d),[.025,.975],method="linear")
    result=dict(people=len(d),paired=float(d.mean()),left=float(ab[:,0].mean()),
                right=float(ab[:,1].mean()),positive=int((d>0).sum()),negative=int((d<0).sum()),
                low=float(low),high=float(high),strata=per_scene)
    if primary:
        result["test"]=signflip(d,key,mc)
    return result


def conclude(entries):
    corrected=holm([e["estimate"].get("test",{}).get("p",1.) for e in entries])
    for entry,p in zip(entries,corrected,strict=True):
        est=entry["estimate"]
        entry["p_holm"]=p
        entry["primary_pass"]=bool(est["people"] and p<.05 and
                                   (est["low"]>0 if entry["direction"]==1 else est["high"]<0))
        for gate in entry["guards"]:
            result=gate["estimate"]
            low,high=gate["minimum"],gate["maximum"]
            gate["pass"]=bool(result["people"] and (low is None or result["low"]>=low)
                              and (high is None or result["high"]<=high))
        entry["pass"]=entry["primary_pass"] and all(g["pass"] for g in entry["guards"])
    return entries


def study(target,null,*,bootstrap=BOOT,mc=MC):
    both={"target":target,"null":null}
    if (any(v["null"] for v in target) or any(not v["null"] for v in null)
            or {v["actor"] for v in target}&{v["actor"] for v in null}):
        raise ValueError("Wrong splits or shared actors")
    decisions=[]
    for label,a,b,which,outcome,goal,limits in CLAIMS:
        def estimate(source,metric,primary=False):
            key=".".join((a,b,source,metric))
            return compare(both[source],a,b,metric,key=key,primary=primary,bootstrap=bootstrap,mc=mc)
        decisions.append(dict(id=label,left=a,right=b,split=which,metric=outcome,direction=goal,
                              estimate=estimate(which,outcome,True),
                              guards=[dict(split=s,metric=m,minimum=lo,maximum=hi,estimate=estimate(s,m))
                                      for s,m,lo,hi in limits]))
    return dict(seed=SEED,bootstrap=bootstrap,monte_carlo=mc,numpy=np.__version__,
                receipts={k:panel.digest(r) for k,r in both.items()},decisions=conclude(decisions))


def validate(rows,*,people,per_scene,days,null):
    if not rows or len(rows)!=people or len({r["actor"] for r in rows})!=people:
        raise ValueError("Wrong number of actors")
    if set(Counter(r["scene"] for r in rows).values())!={per_scene}:
        raise ValueError("Unexpected stratum size")
    methods=set(rows[0]["methods"])
    if len(methods)!=77:
        raise ValueError("Incomplete panel")
    for row in rows:
        if row["null"]!=null or row["day_count"]!=days or set(row["methods"])!=methods:
            raise ValueError("Incomplete row")
        for group in row["methods"].values():
            z=Counter(group)
            if z["n"]!=2*days or not 0<=z["edits"]<=2*days:
                raise ValueError("Incorrect exposure count")
            if not null and (z["edits"]!=z["benefit"]+z["harm"] or not 0<=z["hits"]<=z["n"]):
                raise ValueError("Broken update counts")
            if null and {"hits","harm","wrong"} & set(group):
                raise ValueError("Scored undefined preference")
