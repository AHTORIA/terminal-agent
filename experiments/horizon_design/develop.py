"""Reproduce the R33 development sweep only. Calibration/test data are not accepted."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
from functools import partial
from argparse import ArgumentParser
import json
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from benchmarks.horizon_shift import api
from experiments.horizon_design import robust
from experiments.observability_controls.methods import _summarize


def sweep(samples):
    trials=[]
    inferred=[]
    for shape,rows in samples.items():
        valid=[r for r in rows if r["valid"]]
        counts=Counter(r["cluster"] for r in valid)
        weights=np.array([1/len(counts)/counts[r["cluster"]] for r in valid])
        truth=np.array([r["delta"] for r in valid])
        values=[r["predictions"]["post"]["meta"] for r in valid]
        B=np.array([v["paired"] for v in values])
        def stats(low,high):
            loss=float(weights@(high-low+20.*np.maximum(0.,np.maximum(low-truth,truth-high))))
            cover=float(weights@((low<=truth)&(truth<=high)))
            wrong=float(weights@(((low>0)&(truth<=0))|((high<0)&(truth>=0))))
            return dict(loss=round(loss,10),covered=round(cover,10),wrong=round(wrong,10))
        for eps in (0.,.02,.04,.055,.075,.1):
            acts=np.array([robust.minimax(v["values"],v["mass"],v["paired"],eps) for v in values])
            low,high,_=acts.T
            width=.5*(high-low)
            for inertia in (0,1,2,4,8):
                center=(high+low)/2/(1+inertia*B**2)
                for scale in (1.,1.2,1.4,1.6):
                    m=stats(np.clip(center-scale*width,-1,1),np.clip(center+scale*width,-1,1))
                    trials.append(dict(**m,shape=shape,eps=eps,inertia=inertia,factor=scale))
        # A pure posterior gets its own selection on the same development cells.
        for scale in (1.,1.2,1.4,1.6,1.625,1.8,2.,2.2):
            acts=[_summarize(np.array(v["mass"]),inflation=scale) for v in values]
            m=stats(np.array([a["lo"] for a in acts]),np.array([a["hi"] for a in acts]))
            inferred.append(dict(**m,shape=shape,factor=scale))
    def best(eligible):
        return min((row for row in eligible if row["covered"]>=.90),key=lambda row:row["loss"])
    return dict(best=best(trials),no_contamination=best([r for r in trials if r["eps"]==0.]),
                bayes=best(inferred),trials=trials,bayes_trials=inferred)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--from-cache",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--replicate",action="store_true")
    args=parser.parse_args()
    cache={}
    digests={}
    for shape in (8,3,14):
        if args.from_cache:
            path=args.from_cache/f"h33-posterior-{shape}.json"
            rows=json.loads(path.read_bytes())
        else:
            rows=api.evaluate("dev",{"post":partial(robust.input_summary,shape=float(shape))})
        summary=api.verify("dev",rows)
        if summary["failures"]["post"] or summary["disagreement"]["post"]:
            raise ValueError("invalid dev predictions")
        cache[shape]=rows
        digests[str(shape)]=sha256(api.encode(rows)).hexdigest()
    result=dict(digests=digests,**sweep(cache))
    print(result["best"],result["no_contamination"],result["bayes"])
    print(sha256(api.encode(result)).hexdigest())
    if args.replicate:
        if api.encode(result)!=Path(__file__).with_name("selection.json").read_bytes().strip():
            raise ValueError("development result changed")
    elif args.out:
        with args.out.open("xb") as f:
            f.write(api.encode(result)+b"\n")


if __name__=="__main__":
    main()
