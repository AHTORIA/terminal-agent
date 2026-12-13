"""One synthetic dev sweep, with only a fixed dev entry point. No holdout access."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean
import sys
from time import perf_counter

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from experiments.consent_world.api import run
from experiments.consent_controls import policy as controls

SEEDS=(2026,2027,2028)
FAMILIES={"ids":(1/64,1/24,0.),"window":(56,28,112),"discount":(42,14),"acts":(1.,.5)}
INPUTS=(HERE/"PLAN.md",HERE/"development.py",HERE/"policy.py",
        HERE.parent/"consent_world/PROTOCOL.md",HERE.parent/"consent_world/api.py")


def stamp():
    return {p.relative_to(ROOT).as_posix():sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
            for p in INPUTS}


def summarize(user):
    days=user.days
    free=[d for d in days if len(d.move.allowed)==2]
    if not free or len(days)!=128:
        raise ValueError("Missing development opportunities")
    cost=0
    for item in days:
        m=item.move
        if m.remaining!=24-cost or m.can_randomize!=(item.offer and cost<24):
            raise ValueError("Inconsistent assignment budget")
        if m.action not in m.allowed or (m.explore and not m.can_randomize):
            raise ValueError("Assignment violates authorization")
        if m.explore!=(0<m.p_ask<1):
            raise ValueError("Undeclared randomization")
        if len(m.allowed)==1 and (m.claim is not None or m.p_ask!=m.allowed[0]):
            raise ValueError("Forced action was not respected")
        cost+=int(m.explore)
    if cost>24:
        raise ValueError("Invalid budget")
    def rates(rows):
        if not rows:
            return None
        n=len(rows)
        return dict(n=n,
                    loss=fmean(max(r.u0,r.u1)-((1-r.move.p_ask)*r.u0+r.move.p_ask*r.u1) for r in rows),
                    action=fmean((r.u0,r.u1)[r.move.action] for r in rows),
                    outcomes=fmean((r.y0,r.y1)[r.move.action] for r in rows),
                    coverage=sum(r.move.claim is not None for r in rows)/n,
                    wrong=sum(r.move.claim is not None and r.move.claim!=r.truth for r in rows)/n,
                    ever=int(any(r.move.claim is not None for r in rows)))
    return dict(free=rates(free),directed=rates([r for r in free if r.truth is not None]),
                neutral=rates([r for r in free if r.truth is None]),cost=cost)


def aggregate(rows):
    result={"experiments_per_person":fmean(r["cost"] for r in rows),
            "opportunities":sum(r["free"]["n"] for r in rows)}
    for k in ("free","directed","neutral"):
        panel=[r[k] for r in rows if r[k]]
        columns=("loss","action","outcomes","coverage","wrong","ever")
        if k!="directed":
            columns=tuple(s for s in columns if s!="wrong")
        result[k]=dict(people=len(panel),**{s:fmean(x[s] for x in panel) for s in columns}) if panel else None
    return result


def score(factory,seed):
    elapsed=0.
    def timed():
        actor=factory()
        def answer(v):
            nonlocal elapsed
            start=perf_counter()
            choice=actor(v)
            elapsed+=perf_counter()-start
            return choice
        return answer
    started=perf_counter()
    panel=run("dev",timed,random_seed=seed)
    runtime=perf_counter()-started
    if len(panel)!=64:
        raise ValueError("Unexpected dev size")
    rows=[summarize(user) for user in panel]
    audit=sha256(json.dumps([[tuple(r.move) for r in user.days] for user in panel],
                            allow_nan=False,separators=(",",":")).encode()).hexdigest()
    return dict(seed=seed,sha_moves=audit,summary=aggregate(rows),
                clock=dict(engine_plus_policy=runtime,policy=elapsed))


def evaluate(factory):
    trials=[score(factory,seed) for seed in SEEDS]
    return dict(loss=fmean(x["summary"]["free"]["loss"] for x in trials),
                cost=fmean(x["summary"]["experiments_per_person"] for x in trials),trials=trials)


def tune():
    selected,sweep={},{}
    for kind,settings in FAMILIES.items():
        cells=[]
        for value in settings:
            factory=controls.build({**controls.SETTINGS,kind:value})["r24x_"+kind]
            result=evaluate(factory)
            cells.append(dict(value=value,**result))
            print(kind,value,result["loss"],result["cost"],flush=True)
        best=min(x["loss"] for x in cells)
        selected[kind]=next(x["value"] for x in cells if x["loss"]<=best+.001)
        sweep[kind]=cells
    return dict(selected=selected,sweep=sweep)


def final():
    scores={}
    for name,factory in controls.FACTORIES.items():
        result=evaluate(factory)
        if name=="r24x_coin" and result["cost"]>24:
            raise ValueError("Budget error")
        scores[name]=result
        print(name,result["loss"],result["cost"],flush=True)
    return dict(selected=controls.SETTINGS,scores=scores)


def without_clocks(data):
    if isinstance(data,dict):
        return {k:without_clocks(v) for k,v in data.items() if k not in ("clock","inputs")}
    if isinstance(data,list):
        return [without_clocks(x) for x in data]
    return data


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=("tune","final"))
    dest=parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("--save",type=Path)
    dest.add_argument("--verify",type=Path)
    args=parser.parse_args()
    pins=stamp()
    results=dict(operation=args.operation,inputs=pins,python=list(sys.version_info[:3]),split="dev",
                 **(tune() if args.operation=="tune" else final()))
    if pins!=stamp():
        raise ValueError("Implementation changed during run")
    print("selected",results["selected"])
    if args.save:
        with args.save.open("x",encoding="utf8",newline="\n") as h:
            json.dump(results,h,indent=2,sort_keys=True,allow_nan=False)
            h.write("\n")
    else:
        previous=json.loads(args.verify.read_bytes())
        for k,h in pins.items():
            if args.operation=="tune" and k.endswith("/policy.py"):
                continue  # default SETTINGS are populated after the sweep
            if h!=previous["inputs"][k]:
                raise ValueError("Inputs changed: "+k)
        if without_clocks(previous)!=without_clocks(results):
            raise ValueError("Development results changed")
        print("verified all decisions and scores")


if __name__=="__main__":
    main()
