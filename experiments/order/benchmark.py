"""Synthetic comparison of order and day effects. Uses no model or public archive."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import platform
import sys
from time import perf_counter

sys.path.insert(0,str(Path(__file__).resolve().parent))
from methods import predict, HERE, ROOT
from evaluate import aggregate, contrast, counts, digest, eligible, save, sha
from run import population as old_population, sources as original_sources

TEST = ("test","ood","bias-ood","order-ood","null")
DEV = ("dev","external","bias-dev","order-dev","validation")


def population(name):
    if name.startswith("order") or name=="null":
        from feedback_order.stream import users
        return users(name.split("-")[-1])
    return old_population(name)


def sources():
    files = [ROOT/"examples/emotional-companion/core/cycles.py",HERE.parent/"feedback_review/matched.py",
             HERE.parent/"feedback_order/stream.py",HERE.parent/"feedback_order/comparator.py",
             *sorted(HERE.glob("*.py"))]
    return {**original_sources(), **{p.relative_to(ROOT).as_posix():sha(p) for p in files}}


def monitor(days, choices, signal, null):
    n=len(days)
    if len(choices)!=n or any(len(p)!=2 or any(a not in (0,1) for a in p) for p in choices):
        raise ValueError("Missing or invalid decision")
    row = Counter(cases=2*n,changes=sum(x!=y for p,q in zip(choices,choices[1:]) for x,y in zip(p,q)))
    if signal is not None:
        values,cut=signal
        if len(values)!=n or any(len(v)!=2 for v in values):
            raise ValueError("Bad evidence series")
        for t,ev in enumerate(values):
            for c,v in enumerate(ev):
                if abs(v)>=cut:
                    row["expressed"]+=1
                    row["ever"]=1
                    if not null:
                        row["right"]+=int((v>0)==days[t][2][c])
    return dict(row)


def evidence_table(records,null):
    def avg(key):
        return round(sum(r["proof"][key] for r in records)/len(records),7)
    report=dict(people=len(records),mean_pairs=avg("pairs"),mean_variable=avg("variable"),
                mean_informative=avg("informative"),
                j_crossed=sum(r["proof"]["j_peak"]>=math.log(20) for r in records),
                h_crossed=sum(r["proof"]["h_peak"]>=math.log(20) for r in records))
    rates={}
    for code in records[0]["monitor"]:
        z=Counter()
        for r in records:
            z.update(r["monitor"][code])
        info=dict(changes=z["changes"],opportunities=z["cases"]-2*len(records))
        if code in records[0]["cutoffs"]:
            info.update(above=z["expressed"],ever=z["ever"],n=z["cases"],cut=records[0]["cutoffs"][code])
            if not null:
                info["right"]=z["right"]
        rates[code]=info
    report["activities"]=rates
    return report


def study(name,out,target):
    null=name=="null"
    people=set()
    rows=defaultdict(list)
    groups=defaultdict(list)
    results=[]
    times=[]
    for i,(actor,g,days) in enumerate(population(name)):
        if actor in people:
            raise ValueError("Repeated actor")
        people.add(actor)
        observed=tuple((m,c) for m,c,_ in days)
        started=perf_counter()
        decisions,signals,proof=predict(observed)
        times.append(perf_counter()-started)
        signature=dict(actor=actor,visible=digest(observed),choices={
            k:"".join(str(2*x+y) for x,y in v) for k,v in decisions.items()})
        save(out/"predictions"/f"{i:04}.json",signature)
        if not all((truth==(None,None)) if null else
                   (len(truth)==2 and all(q in (0,1) for q in truth)) for _,_,truth in days):
            raise ValueError("Missing target or invalid null series")
        cutoffs={k:(2. if k.startswith("r19x_") else .8) for k in signals}
        item=dict(group=g,actor=actor,days=digest(days),proof=proof,cutoffs=cutoffs,monitor={
            k:monitor(days,v,(signals[k],cutoffs[k]) if k in signals else None,null) for k,v in decisions.items()})
        if not null:
            mask=eligible(days)
            item["scores"]={k:counts(mask,v) for k,v in decisions.items()}
            for k,v in item["scores"].items():
                rows[k].append(v)
        save(out/"scored"/f"{i:04}.json",item)
        results.append(item)
        groups[g].append(item)
        if (i+1)%20==0:
            print(i+1,round(sum(times),2),flush=True)
    if not results:
        raise ValueError("Empty stream")
    final=dict(name=name,people=len(people),kind="synthetic",null=null,information=evidence_table(results,null),
               categories={group:evidence_table(items,null) for group,items in groups.items()},
               scored=digest(results),predictions=digest([sha(f) for f in sorted((out/"predictions").glob("*.json"))]))
    if not null:
        agg={k:aggregate(v) for k,v in rows.items()}
        final["totals"]=agg
        final["scenarios"]={group:{k:aggregate(r["scores"][k] for r in items) for k in agg}
                            for group,items in groups.items()}
        final["control"]=target or max((k for k in agg if k.startswith("r19x_")),
                                       key=lambda k:(agg[k]["match"],k))
        if target:
            pairs=(("pair","mix"),("pair","G"),("pair","r17x_gls"),("pair",target),
                   ("J","H"),("J","pair_H"),("J",target),("J","J_matched"),
                   ("pair","pair_matched"),("pair","pair_fixed"),("G","G_ind"),
                   ("G","G_matched"),("H","H_matched"),("mix","mix_matched"),
                   ("pair","pair_local"))
            final["comparisons"]={a+"-"+b:contrast(rows[a],rows[b]) for a,b in pairs}
        print("selected",final["control"],"match",
              {k:agg[k]["match"] for k in ("G","G_matched","H","J","mix","pair","r17x_gls",final["control"])})
    save(out/"summary.json",final)
    print(name,len(people),"inference",round(sum(times),3),
          {k:v for k,v in final["information"].items() if k!="activities"})


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--split",choices=DEV+TEST,required=True)
    parser.add_argument("--release",action="store_true")
    parser.add_argument("--freeze",type=Path)
    args=parser.parse_args()
    if args.split in TEST and not (args.release and args.freeze):
        parser.error("Freeze and release required")
    if args.out.resolve().is_relative_to(ROOT):
        parser.error("Keep intermediate files outside the repository")
    spec=sources()
    target=None
    if args.freeze:
        fixed=json.loads(args.freeze.read_bytes())
        if fixed["sources"]!=spec:
            raise ValueError("Changed source")
        target=fixed["control"]
    save(args.out/"definition.json",dict(split=args.split,sources=spec,
         python=platform.python_version(),control=target))
    study(args.split,args.out,target)


if __name__=="__main__":
    main()
