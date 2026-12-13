"""R31 post-release audit. Usage: python -I -B -X utf8 review.py RUN_FOLDER [--json].

Only reads two raw run files and the frozen registration. No predictor, original
world or scoring code imported. Results go to stdout. Requires NumPy.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from reconstruct import Q, encode, must, verify
from diagnostics import probe

REGISTRATION="515f43c899912248cecfe8a14dab4f9e98ddb016e0c8c0dcf80c7df468a6196e"
KEYS=("interval_score","width","miss_penalty","covered","usable_coverage","declared","wrong","correct",
      "failed","absolute_error","squared_error","signed_utility","verified","truth_size","aligned_point")
PRIMARY="capacity"


def load(path):
    raw=path.read_bytes()
    document=json.loads(raw)
    must(raw.strip()==encode(document),(path.name,"non-canonical input"))
    return document,sha256(raw).hexdigest(),sha256(raw.strip()).hexdigest()


def single(r,method):
    truth=r["delta"]
    p=r["predictions"][method]
    l,h,e,bad=p["lo"],p["hi"],p["estimate"],p["failed"]
    must(type(bad) is bool and -1<=l<=h<=1 and -1<=e<=1,(r["uid"],method,"invalid record"))
    if bad:
        must((l,h,e)==(-1,1,0),(r["uid"],method,"bad fallback"))
    width=h-l
    # Piecewise distance avoids rounding in midpoint reconstruction.
    ok=l<=truth<=h
    penalty=0. if ok else 20*((l-truth) if truth<l else (truth-h))
    sign=int(l>0)-int(h<0)
    wrong=sign!=0 and truth*sign<=0
    right=truth*sign>0
    return [width+penalty,width,penalty,ok,ok and not bad,sign!=0,wrong,right,bad,abs(e-truth),
            (e-truth)**2,right-9*wrong,r["n_verified"],abs(truth),e*((truth>0)-(truth<0))]


def aggregate(rows,methods):
    group=defaultdict(list)
    scene={}
    for row in rows:
        cluster=row["cluster"]
        scene[cluster]=row["scene"]
        group[cluster,row["budget"]].append([single(row,m) for m in methods])
    ids=sorted(scene)
    panel=np.array([[np.mean(group[c,q],axis=0) for q in Q] for c in ids])
    must(panel.shape==(240,3,14,len(KEYS)),"incomplete panel")
    return np.array([scene[c] for c in ids]),panel


def describe(panel,methods):
    out={}
    for j,m in enumerate(methods):
        values=dict(zip(KEYS,panel[:,:,j,:].mean(axis=(0,1)).tolist()))
        if values["declared"]:
            values["wrong_given_declaration"]=values["wrong"]/values["declared"]
        else:
            values["wrong_given_declaration"]=None
        values["rmse"]=values["squared_error"]**.5
        out[m]=values
    return out


def summaries(panel,scene,methods):
    valid=~np.isin(scene,["b10","b11"])
    out={}
    for name in ["valid","stress"]+sorted(set(scene)):
        mask=valid if name=="valid" else ~valid if name=="stress" else scene==name
        sub=panel[mask]
        out[name]={str(q):describe(sub[:,i:i+1],methods) for i,q in enumerate(Q)}
        out[name]["pooled"]=describe(sub,methods)
    return out


def contrasts(config,scene,panel):
    # Common draws over the same 200 independent clusters. Mirror pairs are inseparable.
    methods=config["methods"]
    valid=~np.isin(scene,["b10","b11"])
    strata=scene[valid]
    n=len(strata)
    result={}
    columns=[]
    for letter,other,budgets,threshold in config["family"]:
        sub=panel[valid][:,[Q.index(q) for q in budgets]]
        a,b=methods.index(PRIMARY),methods.index(other)
        gap=(sub[:,:,b,0]-sub[:,:,a,0]).mean(axis=1)
        columns.append(gap)
        coverage=sub[:,:,a,KEYS.index("usable_coverage")].mean()
        wrong=sub[:,:,a,KEYS.index("wrong")].mean()
        failures=int((sub[:,:,[a,b],KEYS.index("failed")]>0).any(axis=(1,2)).sum())
        sd=gap.std(ddof=1)
        wins=int(np.count_nonzero(gap>1e-12))
        losses=int(np.count_nonzero(gap< -1e-12))
        result[letter]=dict(comparator=other,gain=float(gap.mean()),minimum=threshold,
                            win_tie_loss=[wins,n-wins-losses,losses],d=float(gap.mean()/sd) if sd else None,
                            usable_coverage=float(coverage),wrong=float(wrong),failed_clusters=failures)
    x=np.column_stack(columns)
    rng=np.random.default_rng(config["seed"])
    boot=np.zeros((config["bootstrap"],len(columns)))
    for stratum in sorted(set(strata)):
        block=x[strata==stratum]
        k=len(block)
        mult=rng.multinomial(k,[1/k]*k,size=len(boot))
        boot+=mult@block
    limits=np.percentile(boot/n,[2.5,97.5],axis=0)
    rng=np.random.default_rng(config["seed"]+1)
    observed=abs(x.sum(axis=0))
    exceed=np.zeros(len(columns),dtype=np.int64)
    left=config["paired_flips"]
    while left:
        draws=min(left,500)
        weights=rng.integers(0,2,size=(draws,n),dtype=np.int8)*2-1
        exceed+=(abs(weights@x)>=observed-1e-12).sum(axis=0)
        left-=draws
    p=(exceed+1)/(1+config["paired_flips"])
    rank=np.argsort(p,kind="stable")
    adjusted=np.empty_like(p)
    adjusted[rank]=np.minimum(1,np.maximum.accumulate(p[rank]*np.arange(len(p),0,-1)))
    for j,v in enumerate(result.values()):
        checks=dict(practical=v["gain"]>=v["minimum"],positive_interval=bool(limits[0,j]>0),
                    holm=bool(adjusted[j]<=.05),coverage=v["usable_coverage"]>=.9,
                    wrong=v["wrong"]<=.05,clean=v["failed_clusters"]==0)
        v.update(interval=limits[:,j].tolist(),p=float(p[j]),holm=float(adjusted[j]),
                 failed_checks=[k for k,ok in checks.items() if not ok],passed=all(checks.values()))
    return result


def mirrors(rows,methods):
    groups=defaultdict(list)
    for r in rows:
        if r["scene"]=="b8" or r["scene"]=="b7" and not r["budget"]:
            groups[r["scene"],r["budget"],r["cluster"]].append(r)
    result=defaultdict(lambda:defaultdict(list))
    for (s,q,c),pair in groups.items():
        a,b=pair
        d=abs(a["delta"])
        for m in methods:
            p=a["predictions"][m]
            l,h=p["lo"],p["hi"]
            miss=int(not (l<=d<=h))+int(not (l<=-d<=h))
            score=(single(a,m)[0]+single(b,m)[0])/2
            # Pairwise lower bounds follow by the triangle inequality.
            must(score>=2*d-1e-12 and (single(a,m)[9]+single(b,m)[9])/2>=d-1e-12,
                 (m,c,"mirror lower bound"))
            result[f"{s}/{q}"][m].append([miss,h-l<2*d,abs(p["estimate"])>d,
                                          l>0 or h<0,h-l,score,2*d,(l+h)/2])
    out={}
    for k,tracks in result.items():
        out[k]={}
        for method,values in tracks.items():
            v=np.array(values)
            out[k][method]=dict(both_one_neither=np.bincount(v[:,0].astype(int),minlength=3).tolist(),
                                too_narrow=int(v[:,1].sum()),outside=int(v[:,2].sum()),
                                claims=int(v[:,3].sum()),width=float(v[:,4].mean()),
                                score=float(v[:,5].mean()),lower_bound=float(v[:,6].mean()),
                                abs_center=float(abs(v[:,7]).mean()))
    return out


def timing(times,methods,n):
    must(set(times)==set(methods),"timing methods")
    summary={}
    for method,t in times.items():
        must(len(t)==n and all(type(x) is int and x>=0 for x in t),"bad nanoseconds")
        ms=np.array(t)/1e6
        summary[method]=dict(total_s=sum(t)/1e9,mean_ms=float(ms.mean()),median_ms=float(np.median(ms)),
                             p95_ms=float(np.percentile(ms,95)),max_ms=float(ms.max()))
    return summary


def review(folder):
    registration,_,key=load(HERE.parent/"partial_feedback"/"registration.json")
    must(key==REGISTRATION,"wrong registration")
    rows,raw,canonical=load(folder/"predictions.json")
    times,traw,tc=load(folder/"timings.json")
    methods=registration["methods"]
    must(all(set(r["predictions"])==set(methods) for r in rows),"missing method")
    identity=verify(rows)
    identity.update(predictions_raw=raw,predictions_canonical=canonical,
                    timing_raw=traw,timing_canonical=tc,registration=key,
                    failed_predictions=sum(p["failed"] for r in rows for p in r["predictions"].values()))
    scene,panel=aggregate(rows,methods)
    metrics=summaries(panel,scene,methods)
    return dict(audit=identity,contrasts=contrasts(registration,scene,panel),
                metrics=metrics,mirror=mirrors(rows,methods),diagnostics=probe(rows,metrics),
                time=timing(times,methods,len(rows)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--json",action="store_true")
    args=parser.parse_args()
    report=review(args.folder)
    if args.json:
        print(encode(report).decode())
        return
    print(report["audit"])
    for key,d in report["contrasts"].items():
        print(key,d)
    print("group,method,budget,IS,width,miss_penalty,coverage,declared,wrong,MAE")
    for group,records in report["metrics"].items():
        for m in ("capacity","linkbayes","vexact","switch","no_sign","relaxed"):
            for q,r in records.items():
                z=r[m]
                print(group,m,q,*(f"{z[k]:.6f}" for k in
                      ("interval_score","width","miss_penalty","covered","declared","wrong","absolute_error")),sep=",")
    print("Full recalculation SHA-256",sha256(encode(report)).hexdigest())


if __name__=="__main__":
    main()
