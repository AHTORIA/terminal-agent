"""Portable predictions + independent paired, stratified reanalysis. Synthetic data only."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys
import json

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"order"))
from benchmark import population, sources, ROOT
from evaluate import aggregate, counts, eligible, RATIOS, sha, save, digest, dumps

SPLITS = ("dev","external","validation","bias-dev","order-dev","test","ood","bias-ood","order-ood","null")
UNSEEN = SPLITS[5:]
IDENTIFIERS = {"16":("idx","visible_sha","kind","sha"),
               "17":("pid","visible_sha","group","trajectory"),
               "19":("actor","visible","group","days")}


def read(f):
    return json.loads(f.read_bytes())


def require(ok,why):
    if not ok:
        raise ValueError(why)


def rounds(split):
    if split in ("dev","external","validation","test","ood"):
        yield "16"
    if split not in ("order-dev","order-ood","null"):
        yield "17"
    yield "19"


def file_digest(obj):
    return sha256((dumps(obj)+"\n").encode()).hexdigest()


def draws(groups,n=10000,seed=1729):
    rng=np.random.default_rng(seed)
    groups=np.asarray(groups)
    chunks=[]
    for g in sorted(set(groups)):
        idx=np.flatnonzero(groups==g)
        chunks.append(idx[rng.integers(len(idx),size=(n,len(idx)))])
    return np.concatenate(chunks,axis=1).astype(np.int32)


def ci_values(x,y,cols,indices):
    num,den=cols
    def totals(rows):
        numer=np.array([r[num] for r in rows],dtype=np.int64)
        denom=np.array([r[den] for r in rows],dtype=np.int64)
        return numer[indices].sum(axis=1),denom[indices].sum(axis=1)
    a,b=totals(x)
    c,d=totals(y)
    allowed=(b>0)&(d>0)
    if not allowed.any():
        return None
    diff=a[allowed]/b[allowed]-c[allowed]/d[allowed]
    return dict(ci=np.quantile(diff,[.025,.975]).round(7).tolist(),missing=int((~allowed).sum()))


def stratify(groups,rows,tests):
    if not tests:
        return {}
    idx=draws(groups)
    rng=np.random.default_rng(1729)
    shape=idx.shape
    simple=rng.integers(0,len(groups),shape,dtype=np.int32)
    signs=2*rng.integers(0,2,shape,dtype=np.int8)-1
    out={}
    for pair,ref in tests.items():
        a,b=pair.split("-")
        x,y=rows[a],rows[b]
        report={}
        for k in ("match","harm_per_day","precision","delay","retention","disagree"):
            if ref[k] is not None:
                u,v=RATIOS[k]
                def fraction(items):
                    return sum(r[u] for r in items)/sum(r[v] for r in items)
                diff=round(fraction(x)-fraction(y),7)
                require(abs(diff-ref[k]["delta"])<2e-7,"Wrong contrast")
                if k in ("harm_per_day","match"):
                    original=ci_values(x,y,(u,v),simple)
                    require(original["ci"]==ref[k]["ci"] and original["missing"]==ref[k]["missing"],
                            "Wrong unstratified paired interval")
                    require(all(p[v]==q[v] for p,q in zip(x,y,strict=True)),"Denominators differ")
                    dv=np.array([p[u]-q[u] for p,q in zip(x,y,strict=True)],dtype=np.int64)
                    pvalue=round((1+int(np.sum(np.abs(signs@dv)>=abs(dv.sum()))))/(len(signs)+1),7)
                    require(ref[k]["permutation_p"]==pvalue,"Wrong paired swap statistic")
                r=ci_values(x,y,(u,v),idx)
                report[k]=dict(delta=diff,raw_ci=ref[k]["ci"],swap=ref[k]["permutation_p"],stratified=r)
        out[pair]=report
    return out


def load_summary(root,n,split):
    suffix="-stable" if n!="19" else "-locked" if split in ("dev","external","bias-dev","order-dev") else ""
    return root/f"r{n}-{split}{suffix}"


def encode(root,dest,split):
    # No raw labels, explanations, or arbitrary names are required in a prediction file.
    people=list(population(split))
    nrounds=list(rounds(split))
    reports={}
    packs=[{} for _ in people]
    for n in nrounds:
        key,view,gname,full=IDENTIFIERS[n]
        folder=load_summary(root,n,split)
        pinned=ROOT/"results"/f"r{n}"/("freeze.json" if n=="19" else "stable.json")
        spec=read(pinned)
        meta=read(folder/"definition.json")
        require(meta["split"]==split and meta["sources"]==spec["sources"],"Unpinned input")
        report=read(folder/"summary.json")
        require(report["people"]==len(people),"Incomplete panel")
        if split in UNSEEN or split=="validation":
            registered={"16":"selection","17":"external","19":"control"}[n]
            require(meta["fixed" if n=="17" else registered]==spec[registered],"Unfrozen control")
        for sub in ("predictions","scored"):
            files=sorted((folder/sub).glob("*.json"))
            require(len(files)==len(people),"Unexpected participants")
            if sub=="predictions" or n=="16":
                stamp=digest([sha(p) for p in files])
            else:
                stamp=digest([read(p) for p in files])
            col="observations" if sub=="scored" and n=="16" else sub
            require(stamp==report[col],"Result receipt mismatch")
        for i,(pid,g,days) in enumerate(people):
            pred=read(folder/"predictions"/f"{i:04}.json")
            scores=read(folder/"scored"/f"{i:04}.json")
            require(scores[key]==pred[key]==pid and g==scores[gname],"Swapped identity")
            require(scores[full]==digest(days),"Different simulator")
            require(pred[view]==digest(tuple((a,c) for a,c,_ in days)),"Different view")
            packs[i][n]=pred["choices"]
        reports[n]=dict(meta=sha(folder/"definition.json"),summary=sha(folder/"summary.json"),
                        checks=report["predictions"],methods=sorted(packs[0][n]),
                        tests=report.get("comparisons",{}))
    records=[]
    for item in packs:
        pool=sorted({v for values in item.values() for v in values.values()})
        codes=[]
        for n in nrounds:
            methods=reports[n]["methods"]
            require(sorted(item[n])==methods,"Method set differs")
            codes.extend(pool.index(item[n][k]) for k in methods)
        records.append([pool,codes])
    save(dest/(split+"-choices.json"),dict(rounds=nrounds,panels=reports,records=records))


def verify(dest,split,root=None):
    pack=read(dest/(split+"-choices.json"))
    people=list(population(split))
    stats={}
    require(pack["rounds"]==list(rounds(split)),"Mismatched rounds")
    start=0
    common={}
    for n in pack["rounds"]:
        key,view,_,_=IDENTIFIERS[n]
        report=pack["panels"][n]
        names=report["methods"]
        grouped=defaultdict(lambda:defaultdict(list))
        by_method=defaultdict(list)
        signature=[]
        expected=None
        if root:
            d=load_summary(root,n,split)
            expected=read(d/"summary.json")
            require(file_digest(expected)==report["summary"],"Mismatched summary")
        for i,((pid,group,days),(pool,codes)) in enumerate(zip(people,pack["records"],strict=True)):
            require(len(codes)==sum(len(p["methods"]) for p in pack["panels"].values()),"Corrupt width")
            require(all(type(k) is int and 0<=k<len(pool) for k in codes),"Corrupt index")
            choices={k:pool[start_index] for k,start_index in zip(names,codes[start:start+len(names)],strict=True)}
            signature.append(file_digest({key:pid,view:digest(tuple((a,c) for a,c,_ in days)), "choices":choices}))
            mask=None if split=="null" else eligible(days)
            if root:
                receipt=read(d/"scored"/f"{i:04}.json")
            for k,s in choices.items():
                require(len(s)==len(days) and set(s)<=set("0123"),"Invalid response")
                shared="G" if n=="16" and k=="joint" else k
                if shared in ("G","H","mix","r17x_gls","soft_vote"):
                    require(common.setdefault((i,shared),s)==s,"Cross-round policy drift")
                if mask is not None:
                    score=counts(mask,[divmod(int(v),2) for v in s])
                    if root:
                        require(score==receipt["scores"][k],"Mismatch when replaying predictions")
                    by_method[k].append(score)
                    grouped[group][k].append(score)
                elif root:
                    require("scores" not in receipt,"Accuracy undefined for null")
        require(digest(signature)==report["checks"],"Cannot recover prediction bytes")
        start+=len(names)
        if split!="null":
            metrics={k:aggregate(v) for k,v in by_method.items()}
            strata={g:{k:aggregate(v) for k,v in z.items()} for g,z in grouped.items()}
            if root:
                require(metrics==expected["totals"] and strata==expected["scenarios"],"Aggregate drift")
            contrasts=stratify([p[1] for p in people],by_method,report["tests"])
            stats[n]=dict(totals=metrics,comparisons=contrasts,
                          group_match={g:{k:v["match"] for k,v in z.items()} for g,z in strata.items()})
        else:
            require(not report["tests"],"Null cannot have label tests")
            stats[n]=dict(unscored=True)
    return dict(kind="synthetic",split=split,people=len(people),person_days=sum(len(p[2]) for p in people),
                data=digest(people),results=stats)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,help="External run root when creating archives")
    p.add_argument("--results",type=Path,default=ROOT/"results/ghj")
    p.add_argument("--splits",nargs="+",choices=SPLITS,default=SPLITS)
    p.add_argument("--release",action="store_true")
    args=p.parse_args()
    if set(args.splits)&set(UNSEEN) and not args.release:
        p.error("Require explicit release for the previously held out panels")
    require(read(ROOT/"results/r19/freeze.json")["sources"]==sources(),"Changed predictor or generator")
    for name in args.splits:
        if args.runs:
            encode(args.runs,args.results,name)
        summary=verify(args.results,name,args.runs)
        out=args.results/(name+".json")
        if args.runs:
            save(out,summary)
        require(sha(out)==file_digest(summary),"Cannot verify export")
        print(name,summary["people"],summary["person_days"],sha(out),flush=True)


if __name__=="__main__":
    main()
