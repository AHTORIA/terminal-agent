"""R33 precommitted effect sizes and clustered paired analysis."""
from __future__ import annotations

from collections import defaultdict
import numpy as np
from benchmarks.horizon_shift import api
from .methods import METHODS

NBOOT = 20000
NTEST = 50000
SEED = 33317
# name, candidate, comparator, absolute decrease required
COMPARISONS = [
    ("A","candidate","linkbayes",.015),
    ("B","candidate","bayes_tuned",.010),
    ("C","candidate","gapmix",.020),
    ("D","candidate","direct",.005),
    ("E","candidate","no_contamination",.005),
    ("F","candidate","no_pair",.002),
    ("G","candidate","retuned_pull",.005),
    ("H","candidate","no_pull",.010),
    ("I","weighted","switch",.010),
    ("J","weighted","weighted_relaxed",.020),
    ("K","weighted","audit",.060),
    ("L","candidate","random_design",.005),
    ("M","candidate","gap_raw",.005),
]
METRICS=("interval_score","covered","width","wrong","declared","correct",
         "absolute_error","squared_error","failed")


def grouped(rows,axis):
    by=defaultdict(list)
    for r in rows:
        by[r[axis]].append(r)
    return dict(sorted(by.items()))


def collect(rows):
    """Average inside cluster, within budget, then over budgets and clusters."""
    values={}
    scenes=[]
    for key,sample in grouped(rows,"cluster").items():
        if len({r["scene"] for r in sample})!=1:
            raise ValueError("one cluster straddles scene strata")
        scenes.append(sample[0]["scene"])
        block=[]
        parts=grouped(sample,"budget")
        if tuple(parts)!=tuple(api.BUDGETS):
            raise ValueError("absent budget")
        for people in parts.values():
            if len({p["uid"] for p in people})!=len(people):
                raise ValueError("duplicate person")
            by_person=[]
            for p in people:
                if set(p["predictions"])!=set(METHODS):
                    raise ValueError("missing method")
                views=[]
                for m in METHODS:
                    fields=api.score(p["predictions"][m],p["delta"])
                    views.append([fields[f] for f in METRICS])
                by_person.append(views)
            block.append(np.mean(by_person,0))
        values[key]=block
    return np.asarray(list(values.values())),np.asarray(scenes)


def draws(scenes):
    rng=np.random.default_rng(SEED)
    out=np.zeros((NBOOT,len(scenes)),dtype=np.int32)
    for scene in sorted(np.unique(scenes)):
        ids=np.flatnonzero(scenes==scene)
        out[:,ids]=rng.choice(ids,(NBOOT,len(ids)))
    return out


def holm(ps):
    running=0.
    result={}
    for i,key in enumerate(sorted(ps,key=ps.get)):
        running=max(running,min(1.,(len(ps)-i)*ps[key]))
        result[key]=running
    return result


def metric(values):
    table={k:float(v) for k,v in zip(METRICS,values,strict=True)}
    table["conditional_error"]=(table["wrong"]/table["declared"] if table["declared"] else None)
    return table


def mirror_stats(rows,method):
    # Count distinct *observations*, including observations shared across budgets.
    groups=grouped(rows,"obs_sha256")
    distinct=[g for g in groups.values() if len({r["delta"] for r in g})>1]
    ok=miss_both=opposite=wrong_direction=0
    for g in distinct:
        truths=sorted({r["delta"] for r in g})
        preds=[r["predictions"][method] for r in g]
        ok+=all(p["lo"]<=r["delta"]<=p["hi"] and not p["failed"]
                for p,r in zip(preds,g,strict=True))
        miss_both+=all(not (p["lo"]<=r["delta"]<=p["hi"]) for p,r in zip(preds,g,strict=True))
        if truths[0]<0<truths[-1]:
            opposite+=1
            wrong_direction+=any(p["lo"]>0 or p["hi"]<0 for p in preds)
    return dict(n=len(distinct),all_covered=ok,none_covered=miss_both,
                opposite=opposite,asserted_despite_opposite=wrong_direction)


def summary(rows,*,boot=True):
    if not rows:
        return {}
    array,scenes=collect(rows)
    main=array.mean(1)
    counts=grouped(rows,"cluster")
    out={}
    indices=draws(scenes) if boot else None
    for i,m in enumerate(METHODS):
        by_scene={s:metric(main[scenes==s,i].mean(0)) for s in sorted(set(scenes.tolist()))}
        raw=[api.score(r["predictions"][m],r["delta"]) for r in rows]
        worst=min(v["covered"] for v in by_scene.values())
        z=main[:,i]
        sums={k:sum(x[k] for x in raw) for k in ("covered","declared","wrong","failed")}
        agg=metric(z.mean(0))
        sums["saturated"]=sum(int(p["predictions"][m].get("meta",{}).get("saturated",False)) for p in rows)
        item=dict(average=agg,raw=sums,by_budget={str(b):metric(array[:,j,i,:].mean(0))
                 for j,b in enumerate(api.BUDGETS)},by_scene=by_scene,worst_coverage=worst,
                 mirror=mirror_stats(rows,m))
        if boot:
            item["intervals"]={k:np.quantile(z[:,j][indices].mean(1),[.025,.975]).tolist()
                               for j,k in enumerate(METRICS[:4])}
        out[m]=item
    return dict(clusters=len(counts),people=len({p["uid"] for p in rows}),rows=len(rows),
                methods=out,scene_sizes={s:int((scenes==s).sum()) for s in sorted(set(scenes.tolist()))})


def compare(rows,formal,audit):
    a,scenes=collect(rows)
    scores=a.mean(1)[:,:,0]
    methods=list(METHODS)
    idx=draws(scenes)
    rng=np.random.default_rng(SEED+1)
    # Shared random signs. They are a sensitivity analysis under symmetry.
    signs=rng.integers(0,2,size=(NTEST,len(scores)),dtype=np.int8)*2-1
    comparisons={}
    for title,current,base,margin in COMPARISONS:
        j,k=methods.index(current),methods.index(base)
        d=scores[:,k]-scores[:,j]
        observed=float(d.mean())
        ci=np.quantile(d[idx].mean(1),[.025,.975]).tolist()
        changes=np.abs(signs@d)
        p=float((1+np.sum(changes>=abs(d.sum())-1e-12))/(NTEST+1))
        cur=formal["methods"][current]["average"]
        good=(cur["covered"]>=.90 and cur["wrong"]<=.03 and cur["declared"]>=.08
              and cur["conditional_error"] is not None and cur["conditional_error"]<=.10)
        clean=not any(audit[key][m] for key in ("failures","disagreement") for m in (base,current))
        comparisons[title]=dict(method=current,comparator=base,minimum=margin,
             gain=observed,interval=ci,p=p,valid_behavior=good,no_faults=clean,
             by_budget=(a[:,:,k,0]-a[:,:,j,0]).mean(0).tolist(),
             win_tie_loss=[int((d>1e-12).sum()),int((abs(d)<=1e-12).sum()),int((d< -1e-12).sum())])
    adjusted=holm({t:c["p"] for t,c in comparisons.items()})
    for t,r in comparisons.items():
        r["holm"]=adjusted[t]
        r["passed"]=bool(r["gain"]>=r["minimum"] and r["interval"][0]>0
                         and r["holm"]<=.05 and r["valid_behavior"] and r["no_faults"])
    return comparisons


def report(rows,audit):
    main=[p for p in rows if p["valid"]]
    stress=[p for p in rows if not p["valid"]]
    formal=summary(main)
    checks=compare(main,formal,audit)
    return dict(verified=audit,primary=formal,stress=summary(stress,boot=False),contrasts=checks,
                performance_claim=all(checks[t]["passed"] for t in "ABCDM"),
                mechanism_claim=all(checks[t]["passed"] for t in "EFGHL"),
                weighted_claim=all(checks[t]["passed"] for t in "IJK"))


def timing(times):
    return {k:dict(n=len(v),total_s=sum(v)/1.e9,mean_ms=sum(v)/len(v)/1.e6,
                   p50_ms=float(np.median(v)/1.e6),p95_ms=float(np.quantile(v,.95)/1.e6))
            for k,v in times.items()}
