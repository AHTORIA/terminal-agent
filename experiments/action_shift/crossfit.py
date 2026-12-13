"""Development only: hold out a whole attribute with all its interventions."""
from pathlib import Path
import argparse
import sys

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from score_maps import f, design, learn, proposals, predictions, KINDS, decode, crossed
from maps import subset


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("data","panels","out"):
        p.add_argument("--"+key,required=True,type=Path)
    args=p.parse_args()
    slots=f.inventory(args.data,"dev",False)
    panels={m:f.read(args.panels/f"{m}.json",slots,m,"dev")[0] for m in f.MODELS}
    base=list(decode(args.data))
    extra=[(a,x,t) for a,u,_ in crossed(args.data) for x,t in u or ()]
    d=design([x for x,_ in base]+[x for _,x,_ in extra],panels)
    gold=np.array([l.correct for _,l in base]+[t for _,_,t in extra])
    attrs=np.array([l.attribute for _,l in base]+[a for a,_,_ in extra])
    stable=np.array([l.kind==KINDS[0] for _,l in base])
    scores={}
    for attr in sorted(set(attrs)):
        train=attrs!=attr
        full=train[:len(base)]
        n=int((~full).sum())
        record=learn(subset(d,train),gold[train].tolist(),int(full.sum()),stable[full].tolist())
        t=subset(d,~train)
        pred=predictions(t,proposals(t,record["specs"]),record["gates"])
        grades={m:v==gold[~train] for m,v in pred.items() if "/" not in m}
        def aggregate(x):
            return [int(x[:n].sum()),int(x[:n][stable[~full]].sum()),int(x[n:].reshape(-1,6).all(axis=1).sum())]
        scores[attr]=dict(n=aggregate(np.ones(len(t["x"]),dtype=bool)),
                          methods={k:aggregate(a) for k,a in grades.items()})
        print(attr, scores[attr]["n"],*[scores[attr]["methods"][m] for m in
                                        ("orig_split","orig_flip","paired_split","paired_direct")])
    f.save(args.out,scores)


if __name__=="__main__":
    main()
