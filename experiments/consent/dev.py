"""Score only the public R24 synthetic development partition. No test switch."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import statistics as st
import sys
from time import perf_counter

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from decision import Policy, Spec, ROOT
from experiments.consent_world.api import run
from experiments.consent_controls.policy import FACTORIES


def initial():
    base=Spec()
    cases={"pred":base}
    for what in ("greedy","coin"):
        cases[what]=replace(base,strategy=what)
    for name in ("hard","assigned","random_only"):
        cases[name]=replace(base,method=name)
    cases["zero_intercept"]=replace(base,intercept=None)
    cases["pool_context"]=replace(base,contextual=False)
    cases["recent"]=replace(base,half=7)
    cases["long"]=replace(base,half=56)
    cases["cue"]=replace(base,cue=1.)
    cases["cue_greedy"]=replace(base,cue=1.,strategy="greedy")
    return cases


def digest(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def files():
    return {p.relative_to(ROOT).as_posix():sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
            for p in [Path(__file__),HERE/"decision.py",HERE/"DEV.md",
                      ROOT/"examples/emotional-companion/core/source_flow.py",
                      HERE.parent/"consent_world/PROTOCOL.md",HERE.parent/"consent_world/api.py",
                      HERE.parent/"consent_controls/policy.py"]}


def summarize(users,decisions):
    person=[]
    for u,outputs in zip(users,decisions,strict=True):
        free=[(d,r) for d,r in zip(u.days,outputs,strict=True) if len(d.move.allowed)==2]
        n=len(free)
        def loss(d,p):
            return max(d.u0,d.u1)-d.u1*p-d.u0*(1-p)
        def avg(fn):
            return st.fmean(fn(d,d.move,r) for d,r in free)
        person.append(dict(uid=u.uid,scene=u.scene,clean=u.clean,
            target=any(d.truth is not None for d,r in free),opportunities=n,
            mixed=avg(lambda d,m,r:loss(d,m.p_ask)),
            greedy_on_own=avg(lambda d,m,r:loss(d,r[0])),
            incorrect=avg(lambda d,m,r:m.claim is not None and m.claim!=d.truth),
            claimed=sum(d.move.claim is not None for d,r in free),
            explored=sum(d.move.explore for d,r in free),
            peak=max(r[1] for r in outputs),min_mass=min(r[2] for r in outputs),
            max_lower=max(r[3] for r in outputs),
            inputs=digest([(d.move.day,d.move.context,d.move.allowed,d.move.request,d.move.refusal,
                           d.y0,d.y1,d.u0,d.u1,d.offer) for d in u.days]),
            behavior=digest([(d.move,r) for d,r in zip(u.days,outputs,strict=True)])))
    def cut(part):
        return dict(n=len(part),loss=st.fmean(x["mixed"] for x in part),
            greedy=st.fmean(x["greedy_on_own"] for x in part),
            explored=st.fmean(x["explored"] for x in part),
            claimed=sum(x["claimed"] for x in part),claimants=sum(x["claimed"]>0 for x in part),
            crossing=sum(x["max_lower"]>80 for x in part),peak=max(x["peak"] for x in part))
    if len(person)!=64 or any(len(x.days)!=128 for x in users):
        raise ValueError("Unexpected dev partition")
    return dict(all=cut(person),target=cut([x for x in person if x["target"]]),
                null=cut([x for x in person if not x["target"]]),
                clean=cut([x for x in person if x["clean"]]),
                other=cut([x for x in person if not x["clean"]]),people=person)


def study(spec,seed,*,shadow=None):
    logged=[]
    def factory():
        learner=Policy(spec)
        source=FACTORIES[shadow]() if shadow else None
        row=[]
        logged.append(row)
        def predict(v):
            decision=learner(v)
            snap=learner.flow.snapshot
            row.append((learner.greedy,learner.flow.peak,snap.feasible_prior,max(snap.lower)))
            return decision if source is None else source(v)
        return predict
    users=run("dev",factory,random_seed=seed)
    return summarize(users,logged)


def analyze(branch,seeds,*,shadow=None):
    outputs=[]
    for seed in seeds:
        for name,spec in branch.items():
            start=perf_counter()
            s=study(spec,seed,shadow=shadow)
            elapsed=perf_counter()-start
            a=s["all"]
            print(seed,name,"%.6f %.6f %.3f %d %d %d"%(a["loss"],a["greedy"],a["explored"],
                  a["claimants"],a["crossing"],a["peak"]),
                  "target %.6f"%s["target"]["loss"],"%.2fs"%elapsed,flush=True)
            outputs.append(dict(name=name,spec=asdict(spec),seed=seed,clock=round(elapsed,4),**s))
    if len({digest([x["inputs"] for x in r["people"]]) for r in outputs})!=1:
        raise ValueError("Unequal potential-world data")
    return outputs


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--shadow",choices=("r24x_coin","r24x_ids"))
    cli.add_argument("--seeds",type=int,nargs="+",default=[2026])
    args=cli.parse_args()
    if args.out.exists() or len(set(args.seeds))!=len(args.seeds):
        cli.error("Choose a new path and distinct seeds")
    stamp=files()
    rows=analyze(initial(),args.seeds,shadow=args.shadow)
    if stamp!=files():
        raise ValueError("Source changed during experiment")
    report=dict(split="dev",participants=64,days=128,model="synthetic only",source=stamp,
                shadow=args.shadow,measure="mixed is the actual history policy, greedy is shadow",rows=rows)
    with args.out.open("x",encoding="utf8",newline="\n") as h:
        json.dump(report,h,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(",",":"))
        h.write("\n")


if __name__=="__main__":
    main()
