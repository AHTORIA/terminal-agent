"""Transfer-map experiment. No tuning on the eight external attributes."""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import features as f
from event_data import KINDS, crossed, decode
from evaluate import lock, stats
from maps import coefficients, design, predictions, proposals, tune


def signature():
    return {**lock(), **{n:f.sha(HERE/n) for n in ("maps.py","score_maps.py","evaluate.py")}}


def transform(table):
    return {k:v.tolist() for k,v in table.items()}


def learn(d, gold, base, stable):
    specs = {
        "orig":coefficients(d,gold,base),
        "paired":coefficients(d,gold,base,augment=True),
        **{m:coefficients(d,gold,base,m,True) for m in d["names"]}}
    primary = {k:v[:base] for k,v in proposals(d,specs).items()}
    gates = tune(primary,d["x"][:base],gold[:base],stable)
    return dict(specs=specs, gates=gates)


def measures(base, stress, pred, labels):
    n = len(base)
    orig = {k:(v[:n]==labels[:n]).astype(int).tolist() for k,v in pred.items()}
    groups = [[f"a/{l.attribute}", l.kind, f"length/{len(x.turns)}", f"frame/{l.frame}",f"pos/{l.position}"]+
              (["default"] if l.author_default else []) for x,l in base]
    tests = {k:(v[n:]==labels[n:]).reshape(-1,6) for k,v in pred.items()}
    joint = {k:np.all(v,axis=1).astype(int).tolist() for k,v in tests.items()}
    sub = {m:{k:int(np.all(v[:,idx],axis=1).sum()) for k,v in tests.items()}
           for m,idx in dict(keep=[0,3],change=[2,4],affirm=[1,5],event=[1,2,4,5]).items()}
    maps = {}
    for k,v in pred.items():
        # The two bins distinguish the two permitted writes, inertia and reversal.
        a = v[n:].reshape(-1,2,3)
        t = 2*a[:,0]+a[:,1]
        maps[k] = {"none":np.bincount(t[:,0],minlength=4).tolist(),
                   "event":np.bincount(t[:,1:].ravel(),minlength=4).tolist()}
    target = "paired_split"
    public = dict(original=stats(orig,groups,target),
                  strict=stats(joint,[[f"a/{a}"] for a,u,_ in stress if u],target),
                  subgroups=sub, maps=maps)
    return public


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--panels",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--freeze",type=Path)
    p.add_argument("--sha256")
    p.add_argument("--release-holdout",action="store_true")
    args = p.parse_args()
    if args.out.resolve().is_relative_to(f.EXP.parent):
        p.error("Only aggregate summaries and calibration can be exported")
    dev = not args.release_holdout
    split = "dev" if dev else "holdout"
    if dev:
        if args.freeze or args.sha256:
            p.error("Unexpected calibration")
    else:
        if not args.freeze or not args.sha256 or f.sha(args.freeze)!=args.sha256:
            p.error("Expected frozen SHA")
        record = json.loads(args.freeze.read_bytes())
        if record["code"]!=signature() or record["split"]!="dev":
            raise ValueError("Wrong code or fit")
    args.out.mkdir(parents=True,exist_ok=False)
    inputs = (args.data,split,args.release_holdout)
    slots = f.inventory(*inputs)
    panels = {m:f.read(args.panels/f"{m}.json",slots,m,split)[0] for m in f.MODELS}
    checks = {m:{k:v for k,v in f.contract(m,split,slots).items() if k not in {"slots","split","fingerprint"}}
              for m in panels}
    if not dev and record["features"]!=checks:
        raise ValueError("Encoder contract mismatch")
    base = list(decode(*inputs))
    stress = list(crossed(*inputs))
    extra = [pair for _,u,_ in stress for pair in u or ()]
    d = design([x for x,_ in base+extra],panels)
    gold = [l.correct for _,l in base]+[t for _,t in extra]
    stable = [l.kind==KINDS[0] for _,l in base]
    if any(d["x"][i]!=(2*gold[i]-1) for i,b in enumerate(stable) if b):
        raise ValueError("No-event choice coverage has changed")
    if dev:
        record = dict(code=signature(),features=checks,fit=learn(d,gold,len(base),stable),split=split)
        f.save(args.out/"calibration.json",record)
    model = record["fit"]
    pred = predictions(d,proposals(d,model["specs"]),model["gates"])
    scores = measures(base,stress,pred,np.asarray(gold))
    for k in model["gates"]:
        hit = scores["original"]["all"]["correct"][k]
        if dev and hit!=model["gates"][k]["constrained"]["correct"]:
            raise ValueError("Tuning mismatch")
        if k.endswith("_split") and sum(z[2] for z in scores["maps"][k].values()):
            raise ValueError("Non-monotone transfer")
        print(k,hit,*[scores["original"][name]["correct"][k] for name in KINDS],
              scores["strict"]["all"]["correct"][k],scores["maps"][k]["event"])
    f.save(args.out/"predictions.json",transform(pred))
    f.save(args.out/"summary.json",dict(scores,split=split,model=f.digest(record),
                                       predictions=f.sha(args.out/"predictions.json")))


if __name__=="__main__":
    main()
