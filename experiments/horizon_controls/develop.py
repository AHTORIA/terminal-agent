"""Recompute the R33 development search, including the post-inspection guard filter."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from benchmarks.horizon_shift import api
from experiments.horizon_controls.design import diagnostic
from experiments.horizon_controls.methods import PARAMS, interval, location_scale


def search(records):
    rows = [r for r in records if r["valid"]]
    freq = Counter(r["cluster"] for r in rows)
    scenes = np.array([r["scene"] for r in rows])
    params = [r["predictions"]["profile"]["meta"] for r in rows]
    truth = np.array([r["delta"] for r in rows])
    weights = np.array([1/freq[r["cluster"]]/len(freq) for r in rows])
    subsets = [weights*(scenes==s)/weights[scenes==s].sum() for s in np.unique(scenes)]
    values = defaultdict(set)
    for r in rows:
        values[r["obs_sha256"]].add(r["delta"])
    shared = np.array([len(values[r["obs_sha256"]])>1 for r in rows])
    if not shared.any():
        raise ValueError("No equal-observation distinct-target examples")

    def assess(c,r):
        miss = np.abs(c-truth)-r
        # The exploratory score used the full, unclipped widths.
        loss = 2*r + 20*np.maximum(miss,0.)
        cover = miss<=0.
        declaration = np.abs(c)>r
        overall = loss@weights
        worst = max(loss@g for g in subsets)
        mae = np.abs(c-truth)@weights
        wrong = (declaration & (truth*c<=0.))@weights
        least = min(cover@g for g in subsets)
        objective = (overall+.35*worst+.25*mae+4*wrong+3*max(.90-cover@weights,0.)
                     +max(.8-least,0.)+max(0.,miss[shared].max()))
        result = [objective,overall,mae,cover@weights,least,worst,cover[shared].mean(),
                  wrong,declaration@weights]
        return tuple(float(v) for v in np.round(result,5))

    grid = product((.5,.625,.75,.875,1.),(1.64,1.9,2.2,2.5),(0.,.25,.5),
                   (.375,.5,.625,.75,100.),(.425,.45,.475,.50,.55),(1.,1.125))
    ranked = sorted((assess(*np.array([location_scale(x,p) for x in params]).T),p) for p in grid)
    guarded = [(s,p) for s,p in ranked if s[4]>=.95 and s[6]==1. and s[7]==0.]
    if guarded[0][1] != PARAMS:
        raise ValueError("The development selection changed")
    center,radius = np.array([location_scale(x) for x in params]).T
    mu,sd,design = np.array([[p[k] for k in ("mean","sd","proxy")] for p in params]).T
    mirrors = defaultdict(list)
    bucket = defaultdict(list)
    for row,c,r in zip(rows,center,radius):
        candidate = interval(c,r,1.)
        s = api.score(candidate,row["delta"])
        bucket[row["budget"],row["cluster"]].append(
            [s[k] for k in ("interval_score","covered","declared","wrong","absolute_error")])
        if len(values[row["obs_sha256"]])>1:
            mirrors[row["obs_sha256"]].append(s["covered"])
    budget = {str(b):np.mean([np.mean(a,axis=0) for (k,_),a in bucket.items() if k==b],axis=0)
              .round(6).tolist() for b in sorted(set(k[0] for k in bucket))}
    return dict(count=len(ranked),passing=len(guarded),best=ranked[0],selected=guarded[:3],budget=budget,
                distinct_target_mirrors=[sum(all(v) for v in mirrors.values()),len(mirrors)],
                evidence=dict(posterior_only=assess(mu,2.6*sd),
                              remove_gap=assess(center,np.minimum(.45,np.maximum(1.64*sd,.75*design))),
                              remove_attenuation=assess(center*(1+(design/.5)**4),radius)))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    args = cli.parse_args()
    timings = {}
    rows = api.evaluate("dev",{"profile":diagnostic},timings=timings)
    receipt = api.verify("dev",rows)
    if receipt["failures"]["profile"] or receipt["disagreement"]["profile"]:
        raise ValueError("Invalid development receipt")
    result = {"receipt":receipt, "search":search(rows)}
    body = json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n"
    target = HERE/"selection.json"
    if args.write:
        with target.open("x",encoding="utf-8",newline="\n") as f:
            f.write(body)
    elif body!=target.read_text(encoding="utf-8"):
        raise ValueError("Selection changed")
    print(json.dumps(result,sort_keys=True))
    print("Mean ms per callback",np.mean(timings["profile"])/1e6)


if __name__=="__main__":
    main()
