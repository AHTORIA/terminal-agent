"""R21 audit. From the Git root: python -I -B experiments/r21_audit/review.py

Uses public per-person counters. No imports from any predictor or original
statistical package. With --details, only the signed synthetic generator is
loaded to recover the original history behind each recorded prediction.
"""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from math import comb, fsum, isclose, lcm
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
for name in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np

LOCK="ab34603435381bce904bf359d1cb6da46a06cf5978a60c982c99b046a0987162"
# Transcribed from the prose registration, with signed gate bounds in pp.
CAP=(("target","harm",None,.5),("target","change",-.75,.75),("null","coverage",None,3.))
QUESTIONS=(
    ("k0","k_raw0","target","accuracy",1,()),
    ("k0","r21x_ridge","target","accuracy",1,()),
    ("k1","matched_k0","target","accuracy",1,CAP),
    ("k1","matched_k_withdraw1","target","accuracy",1,CAP),
    ("adv_paired","k1","target","recovery",1,(("target","retain",-3.,None),)),
    ("adv_retire","adv_paired","target","recovery",1,(("target","harm",None,1.),)),
    ("k1","k_raw1","null","cross",-1,(("target","cross",-10.,None),)),
    ("k1","k0","target","harm",-1,(("target","accuracy",-3.,None),)),
)


def require(assertion,*args):
    if not assertion:
        raise ValueError(args)


def digest(data):
    return sha256(json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def close(x,y):
    require(isclose(x,y,rel_tol=0.,abs_tol=1e-11),x,y)


def check_lock():
    path=ROOT/"experiments/stability/lock.json"
    pins=load(path)
    expected={**pins["files"],**pins["independent_world"],path.relative_to(ROOT).as_posix():LOCK}
    for key,value in expected.items():
        require(sha256((ROOT/key).read_bytes().replace(b"\r\n",b"\n")).hexdigest()==value,key)
    require(pins["seed"]==13371321 and len(pins["comparisons"])==8)
    for i,(x,y,world,m,sign,gates) in enumerate(QUESTIONS,1):
        ready=[[a,b,l/100 if l is not None else None,r/100 if r is not None else None] for a,b,l,r in gates]
        require(pins["comparisons"][i-1]==[f"K{i}",x,y,world,m,sign,ready],i)
    return dict(files=len(expected),lock=LOCK,python=list(sys.version_info[:3]),numpy=np.__version__)


def counters(directory,split):
    people,stratum,days,empty={"test":(192,24,80,False),"null":(192,32,80,True),
                         "dev":(48,8,48,False),"dev-null":(40,10,48,True)}[split]
    doc=load(directory/f"{split}-people.json")
    names=sorted(doc["fields"])
    rows=[]
    for line in doc["people"]:
        fields=line["counts"]
        entry={k:v for k,v in line.items() if k!="counts"}
        require(len(fields)==len(names)==77 and entry["null"]==empty)
        groups={}
        for key,values in zip(names,fields,strict=True):
            counts=dict(zip(doc["fields"][key],values,strict=True))
            observed={k:v for k,v in counts.items() if v is not None}
            require(observed["n"]==2*days and entry["day_count"]==days)
            if not entry["null"]:
                require(observed["harm"]+observed["benefit"]==observed["edits"])
            else:
                require(not ({"hits","harm","benefit","wrong","retain"}&observed.keys()))
            groups[key]=observed
        rows.append(dict(entry,methods=groups))
    require(len(rows)==len({r["actor"] for r in rows})==people)
    require(set(Counter(r["scene"] for r in rows).values())=={stratum})
    require(doc["digest"]==digest(rows))
    return rows


def calibration(archive):
    folder=ROOT/"results/stability"
    development=counters(folder,"dev")
    empty=counters(folder,"dev-null")
    rows=archive["target"]+archive["null"]+development+empty
    for field in ("actor","visible"):
        require(len({r[field] for r in rows})==472,"Duplicate "+field)
    cfg=load(ROOT/"experiments/stability/thresholds.json")
    def totals(method):
        return [sum(row["methods"][method].get(k,0) for row in development) for k in ("edits","claims")]
    anchor=totals("k1")
    require(anchor==[cfg["edits"],cfg["claims"]]==[82,1264])
    actual={}
    for name,pair in cfg["methods"].items():
        t=totals("matched_"+name)
        require(t==[pair["edit"]["count"],pair["claim"]["count"]],name)
        actual[name]=t
    return dict(distinct_actors=472,distinct_visible=472,anchor=anchor,controls=actual)


def metric(row,method,label):
    s=row["methods"][method]
    if label=="cross":
        return s["test_ever"]
    a,b={"harm":("harm","n"),"accuracy":("hits","n"),"recovery":("d7_hits","d7"),
         "retain":("retain_hits","retain"),"change":("edits","n"),"coverage":("claims","n")}[label]
    return s.get(a,0)/s[b] if s.get(b) else None


def pairs(data,left,right,metric_name):
    groups=defaultdict(list)
    for r in sorted(data,key=lambda r:(r["scene"],r["actor"])):
        a=metric(r,left,metric_name)
        b=metric(r,right,metric_name)
        require((a is None)==(b is None))
        if a is not None:
            groups[r["scene"]].append((a,b))
    return groups


def exact_swap(fractions,grid=160):
    """Exact two-sided paired sign flips, even with varying recovery denominators.

    Compress most differences on a coarse common lattice by convolution. Enumerate
    only the remaining residual terms, then count both tails by binary search.
    """
    nonzero=[v for v in fractions if v]
    unit=lcm(*(v.denominator for v in nonzero))
    threshold=abs(sum(int(unit*v) for v in nonzero))
    if threshold==0:
        return 1.
    kernel=Counter({0:1})
    residue=[0]
    require(sum(grid%v.denominator!=0 for v in nonzero)<=20,"Unexpected denominator mix")
    for x in nonzero:
        shift=int(abs(x)*unit)
        if grid%x.denominator:
            residue=[i+sign for sign in (-shift,shift) for i in residue]
        else:
            nxt=Counter()
            for i,n in kernel.items():
                nxt[i-shift]+=n
                nxt[i+shift]+=n
            kernel=nxt
    residue.sort()
    total=sum(kernel.values())*len(residue)
    require(total==2**len(nonzero))
    extreme=0
    for k,n in kernel.items():
        le=bisect_right(residue,-threshold-k)
        ge=len(residue)-bisect_left(residue,threshold-k)
        extreme+=n*(le+ge)
    return extreme/total


def generator(tag):
    tag64=int(sha256(tag.encode()).hexdigest()[:16],16)
    return np.random.default_rng([13371321,tag64])


def bootstrap(group,token):
    rng=generator("bootstrap."+token)
    size=sum(map(len,group.values()))
    out=np.zeros(20000)
    for sample in group.values():
        d=np.array([a-b for a,b in sample])
        draws=rng.integers(len(sample),size=(20000,len(sample)))
        out+=np.take(d,draws).sum(axis=1)
    out.sort()
    # Percentile at (N-1)*q with linear interpolation.
    return [float(np.interp(p*19999,np.arange(20000),out))/size for p in (.025,.975)]


def randomized_test(values,token):
    d=np.array([x for x in values if x])
    require(len(d)>16,"Unexpected number of discordant pairs in registered Monte Carlo runs")
    rng=generator("paired."+token)
    count=0
    cutoff=abs(fsum(d))-1e-12
    for i in range(0,100000,1024):
        b=rng.integers(2,size=(min(1024,100000-i),len(d)),dtype=np.int8)
        # Each sample selects values to keep positive, with the others reversed.
        scores=2.*(b*d).sum(axis=1)-fsum(d)
        count+=int((abs(scores)>=cutoff).sum())
    return (count+1)/100001


def contrast(rows,source,left,right,metric_name,reference):
    strata=pairs(rows[source],left,right,metric_name)
    token=".".join((left,right,source,metric_name))
    paired=[(x,y) for g in strata.values() for x,y in g]
    n=len(paired)
    diff=[x-y for x,y in paired]
    lo,hi=bootstrap(strata,token)
    result=dict(people=n,low=lo,high=hi,paired=fsum(diff)/n,
                positive=sum(v>0 for v in diff),negative=sum(v<0 for v in diff),
                left=fsum(a for a,b in paired)/n,right=fsum(b for a,b in paired)/n)
    for m,x in result.items():
        close(x,reference[m])
    require(set(strata)==set(reference["strata"]))
    for k,v in strata.items():
        require(reference["strata"][k]["n"]==len(v))
        close(reference["strata"][k]["paired"],fsum(a-b for a,b in v)/len(v))
    if "test" in reference:
        test=reference["test"]
        result["raw_p"]=randomized_test(diff,token)
        close(result["raw_p"],test["p"])
        require(test["draws"]==100000 and not test["exact"])
        nz=result["positive"]+result["negative"]
        require(test["nonzero"]==nz)
        wins=max(result["positive"],result["negative"])
        result["two_sided_sign_diagnostic"]=min(1.,2*sum(comb(nz,k) for k in range(wins,nz+1))/2**nz)
        # Every observed proportion is a count divided by at most 160.
        exact=[Fraction(a).limit_denominator(160)-Fraction(b).limit_denominator(160) for a,b in paired]
        for d,f in zip(diff,exact,strict=True):
            close(d,float(f))
        result["exhaustive_signflip_p"]=exact_swap(exact,14 if metric_name=="recovery" else 160)
    return result


def inference(rows,reference):
    require(reference["receipts"]=={k:digest(v) for k,v in rows.items()})
    decisions=reference["decisions"]
    require(len(decisions)==len(QUESTIONS))
    all_tests={}
    for i,(q,original) in enumerate(zip(QUESTIONS,decisions,strict=True),1):
        left,right,split,name,sign,gates=q
        test=f"K{i}"
        require([test,left,right,split,name,sign]==[original[k] for k in
                ("id","left","right","split","metric","direction")])
        main=contrast(rows,split,left,right,name,original["estimate"])
        checks=[]
        for (g,m,a,b),old in zip(gates,original["guards"],strict=True):
            require([old["split"],old["metric"]]==[g,m])
            require((a is None)==(old["minimum"] is None) and (b is None)==(old["maximum"] is None))
            if a is not None:
                close(old["minimum"],a/100.)
            if b is not None:
                close(old["maximum"],b/100.)
            outcome=contrast(rows,g,left,right,m,old["estimate"])
            ok=(a is None or outcome["low"]>=a/100) and (b is None or outcome["high"]<=b/100)
            require(ok==old["pass"],test,m)
            checks.append(dict(split=g,metric=m,approved=ok,estimate=outcome))
        all_tests[test]=dict(main=main,guards=checks,favorable=main["low"]>0 if sign>0 else main["high"]<0)
    order=sorted(all_tests,key=lambda k:all_tests[k]["main"]["raw_p"])
    for i,old in enumerate(decisions,1):
        key=f"K{i}"
        e=all_tests[key]
        adj=min(1.,max((len(order)-j)*all_tests[k]["main"]["raw_p"]
                       for j,k in enumerate(order[:order.index(key)+1])))
        close(adj,old["p_holm"])
        passed=e["favorable"] and adj<.05
        e["holm"]=adj
        e["approved"]=passed and all(g["approved"] for g in e["guards"])
        require(passed==old["primary_pass"] and e["approved"]==old["pass"],key)
    ascending=sorted(all_tests,key=lambda k:all_tests[k]["main"]["exhaustive_signflip_p"])
    highest=0.
    for i,k in enumerate(ascending):
        e=all_tests[k]
        highest=max(highest,(len(ascending)-i)*e["main"]["exhaustive_signflip_p"])
        e["exhaustive_holm"]=min(1.,highest)
    return all_tests


def confounding(n=12):
    """A separate mathematical stress case with a latent common sign.

    No preferences. Each day the logged sign and reaction equal the same
    fresh independent fair coin. A single candidate per day. The observed
    law is unchanged if the reaction instead always copies the action.
    """
    hits=Counter()
    def walk(day,prior,wealth,peak_factor):
        if day==n:
            return
        for action in (-1,1):
            m=Fraction(prior,4+day)
            cap=(1+abs(m))**2
            w=1+Fraction(4,5)*(action-m)**2/cap
            penalty=1+Fraction(4,125)/cap
            new=wealth*w/penalty
            # Grant one dropped observation, including adversarial selection.
            peak=max(peak_factor,w)
            if new/peak>=80:
                hits[day+1]+=2**(n-day-1)
            else:
                walk(day+1,prior+action,new,peak)
    walk(0,0,Fraction(1),Fraction(1))
    probability=Fraction(sum(hits.values()),2**n)
    # Secondary construction with overlap. X chooses the latent sign only
    # 90% of the time and otherwise flips it. All-match histories alone give
    # the following lower bound, independent of what the other paths do.
    lower=probability*Fraction(9,10)**n
    return dict(days=n,trajectories=2**n,ever=sum(hits.values()),probability=float(probability),
                noisy_match_probability=.9,noisy_lower_bound=float(lower),
                first={str(k):v for k,v in sorted(hits.items())})


def summaries(rows):
    test=rows["target"]
    arms=("k0","k1","k_raw0","k_raw1","adv_paired","adv_retire","matched_k0","matched_k_withdraw1","r21x_ridge")
    def count(rs,k):
        t=Counter()
        for r in rs:
            t.update(r["methods"][k])
        d=dict(people=len(rs),opportunities=t["n"],edits=t["edits"],claims=t["claims"],
               ever=t["ever"],persistent=t["persist"])
        if "test_ever" in t:
            d["cross"]=t["test_ever"]
        if "hits" in t:
            d.update(accuracy=t["hits"]/t["n"],hits=t["hits"],wrong=t["wrong"],bad_edits=t["harm"],
                     beneficial_edits=t["benefit"],days_after_change=t["d7"],scored_after_change=t["d7_hits"],
                     retain=t["retain"],retained=t["retain_hits"])
            for label in ("recovery","retain"):
                raw=[x for r in rs if (x:=metric(r,k,label)) is not None]
                d[label+"_subjects"]=len(raw)
                d[label+"_individual_mean"]=fsum(raw)/len(raw) if raw else None
        return d
    panels={}
    for key,pool in rows.items():
        panels[key]=pool
        for label in sorted({r["scene"] for r in pool}):
            panels[label]=[r for r in pool if r["scene"]==label]
    panels["excluding_X08"]=[r for r in test if r["scene"]!="X08"]
    panels["dynamic_X04_X05_X06"]=[r for r in test if r["scene"] in {"X04","X05","X06"}]
    panels["excluding_X03_X07"]=[r for r in test if r["scene"] not in {"X03","X07"}]
    return {s:{a:count(v,a) for a in arms} for s,v in panels.items()}


def assess(path,details=None):
    meta=check_lock()
    archive={"target":counters(path,"test"),"null":counters(path,"null")}
    require(len({r["actor"] for s in archive for r in archive[s]})==384)
    reference=load(path/"test-null-tests.json")
    report=dict(environment=meta,calibration=calibration(archive),statistics=inference(archive,reference),groups=summaries(archive),
                common_cause=confounding(),manifest={f.name:sha256(f.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
                    for f in [path/"test-people.json",path/"null-people.json",path/"test-null-tests.json"]})
    if details:
        sys.path.insert(0,str(HERE))
        from trajectory import inspect_all
        report["chronology"]=inspect_all(archive,details,ROOT)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory",type=Path,default=ROOT/"results/stability")
    p.add_argument("--details",type=Path)
    p.add_argument("--save",type=Path)
    p.add_argument("--verify",type=Path)
    args=p.parse_args()
    result=assess(args.directory,args.details)
    if args.verify:
        saved=load(args.verify)
        if not args.details:
            saved.pop("chronology",None)
        require(digest(result)==digest(saved),"Independent results differ")
    if args.save:
        with args.save.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,sort_keys=True,allow_nan=False,ensure_ascii=False,indent=2)
            f.write("\n")
    print(digest(result),[key for key,row in result["statistics"].items() if row["approved"]])
    print(result["common_cause"])
