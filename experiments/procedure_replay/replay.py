"""Replay public simulated logs through local LangMem or typed controls.

Predictions only. The score function and scorer-side metadata are never called.
Budget counts logical HTTP calls, including failed attempts and nested repairs.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import re
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent/"procedure")]
from native import add_cli, aggregate, config, digest, file_sha, live, write_once
import interface as obs
import focused
import mempabench as mp
from langmem import create_prompt_optimizer

from interface import ARMS, CONTROLLED, KINDS, LEARN, ORDERS, TYPED, accepted, needs_readings, schedule


def identity(args):
    opts = focused.options(getattr(args,"observer","classic"),getattr(args,"reader","legacy"))
    paths = [Path(__file__), Path(obs.__file__), Path(focused.__file__), Path(mp.__file__),
             obs.EXP/"procedure_public/baselines.py",obs.EXP/"procedure_public/baseline_plan.json",
             obs.ROOT/"examples/emotional-companion/core/credit.py", obs.EXP/"procedure_b5/policy.py",
             obs.EXP/"procedure_b5/upstream/gates.py",Path(obs.logging_policy.__file__),
             Path(obs.styles.__file__),Path(obs.styles.competitor.__file__),
             Path(focused.criteria.__file__),focused.criteria.SOURCE,
             obs.EXP/"implicit_control/upstream/value_driven.py",
             obs.ROOT/"examples/emotional-companion/core/credit_bounds.py",
             obs.ROOT/"examples/emotional-companion/core/disputed_style.py"]
    return dict(**config(args), **opts, raw=mp.REVISION, condition=mp.CONDITION,
                code={p.relative_to(obs.ROOT).as_posix():digest(p.read_text(encoding="utf8")) for p in paths},
                cap=args.budget, guide_limit=getattr(args,"guide_limit",obs.MAX_GUIDE), orders=args.orders, archive=mp.HASHES[args.actor])


def frozen_call(path, key, compute, chat, stage, allowance=None):
    token = digest(key)
    claim = path.with_suffix(".pending")
    if any(path.with_suffix(s).exists() for s in (".pending",".interrupted",".writing")):
        raise RuntimeError("Unresolved previous transport. Audit this attempt before continuing.")
    if path.exists():
        old = json.loads(path.read_bytes())
        if old["key"] != token or old["stage"] != stage or old["cap"] != allowance:
            raise ValueError("Checkpoint incompatible with this schedule")
        return old
    model,meter,proc = chat
    if proc.poll() is not None:
        raise RuntimeError("Local server exited")
    path.parent.mkdir(parents=True, exist_ok=True)
    with claim.open("x",encoding="utf8") as lock:
        lock.write(token)
    meter.reset()
    meter.stage = stage
    meter.max_requests = allowance
    result, error = None,None
    if allowance == 0:
        error = "exhausted"
    else:
        try:
            result = compute(model)
        except Exception as exc:
            error = type(exc).__name__
            cause = exc
            while cause is not None:
                if isinstance(cause, RuntimeError) and str(cause)=="Per-trial call budget used":
                    error = "budget_during_edit"
                    break
                cause = cause.__cause__
    row = dict(key=token,stage=stage,cap=allowance,error=error,value=result,**meter.logs())
    if proc.poll() is not None:
        write_once(path.with_suffix(".interrupted"),row)
        raise RuntimeError("Model process stopped. Incomplete calls were not scored.")
    if allowance is not None and len(row["http"])>allowance:
        raise RuntimeError("Transport exceeded budget")
    write_once(path,row)
    claim.unlink()
    return row


def structured(model, system, data, scheme, cap):
    answer = model.bind(response_format=scheme, max_tokens=cap).invoke(
        [("system",system),("user",data)])
    return obs.decode(answer.content,scheme)


def extract(chat, folder, views, observer="classic"):
    readings, calls = [], []
    for i,s in enumerate(views):
        key,system,data,fmt = focused.extract_call(s,observer)
        row = frozen_call(folder/"signals"/f"{i:03}.json",key,
                          lambda model:structured(model,system,data,fmt,256),chat,"extract",1)
        calls.extend(row["http"])
        readings.append(focused.extract_reading(s,row["value"],observer))
        if (i+1)%10==0:
            print("extract",i+1,dict(Counter(r.reason for r in readings)),flush=True)
    write_once(folder/"verified.json",dict(readings=[asdict(r) for r in readings],usage=aggregate(calls)))
    return tuple(readings),calls


def optimize(model, policy, kind, data, limit):
    if kind=="plain":
        messages = "Current guide:\n"+policy+"\n\nNew records:\n"+data
        return structured(model,obs.EDIT,messages,obs.REVISION,limit)["guide"]
    optimizer = create_prompt_optimizer(model,**obs.optimizer_spec(kind))
    return optimizer.invoke({"trajectories":data, "prompt":{
        "prompt":policy,"update_instructions":obs.INSTRUCTIONS}})


def read_guide(arm, q, views, readings, states, capacity=obs.MAX_GUIDE):
    n = q.cutoff
    if n<=0 or n>len(views):
        raise ValueError("Missing visible prefix")
    if arm in obs.logging_policy.ARMS:
        return obs.logging_policy.guide(arm,q,views[:n])
    if arm=="none":
        return obs.BASE
    if arm=="fewshot":
        return obs.retrieval(views[:n],q,capacity=capacity)
    if arm=="facts":
        return obs.retrieval(views[:n],q,facts=[r.fact for r in readings[:n]],capacity=capacity)
    if arm in TYPED:
        return obs.guide(obs.typed(readings[:n],arm))
    return states[max(k for k in states if k<=n)]


def run_arm(args, chat, arm, views, probes, readings, extractor):
    folder = args.out/arm
    capacity = getattr(args,"guide_limit",obs.MAX_GUIDE)
    if capacity not in obs.CAPACITIES:
        raise ValueError("Unregistered guide capacity")
    states, policy = {0:obs.BASE},obs.BASE
    events, calls = [],[]
    for end,kind,data in schedule(arm,views,probes,readings):
        allowed = None if args.budget=="native" else max(0,len(views)-len(calls))
        key = [arm,kind,policy,data]
        row = frozen_call(folder/"edits"/f"{end:03}.json",key,
                          lambda m:optimize(m,policy,kind,data,args.output),chat,"edit",allowed)
        calls.extend(row["http"])
        value = row["value"]
        reason = row["error"]
        if not reason and not accepted(value,capacity):
            reason = "over_capacity" if isinstance(value,str) and value.strip() else "empty"
        new = value if reason is None else policy
        events.append(dict(after=end,changed=new!=policy,guide_size=len(new),failure=reason,
                           attempted=len(row["http"]),new_hash=digest(new)))
        policy = states[end] = new
        print(arm,end,"calls",len(calls),"result",reason or ("changed" if events[-1]["changed"] else "keep"),
              "guide_chars",len(new),flush=True)
    outcomes = {}
    for order in args.orders:
        choices, reader_http, failed = [], [], []
        for i,q in enumerate(probes):
            this = mp.Probe(q.cutoff,q.context,q.attribute,q.options[::-1],q.opening) if order=="reverse" else q
            guide = read_guide(arm,this,views,readings,states,capacity)
            if len(guide)>capacity:
                raise ValueError("Reader guide outside the common budget")
            signature,system,prompt,fmt,limit = focused.choose_call(this,guide,getattr(args,"reader","legacy"))
            # Identical reader prompts within one user, model and run can reuse a
            # deterministic output. Logical and distinct HTTP totals are separate.
            row = frozen_call(args.out/"reads"/(digest(signature)+".json"),signature,
                              lambda m:structured(m,system,prompt,fmt,limit),chat,"read",1)
            reader_http.extend(row["http"])
            if row["error"]:
                failed.append([i,row["error"]])
            parsed = row["value"] or {}
            choices.append(dict(choice=parsed.get("choice"),domain=parsed.get("domain"),key=row["key"],
                                guide_chars=len(guide),guide_sha=digest(guide)))
        outcomes[order]=dict(choices=choices,reader=aggregate(reader_http),failures=failed)
    arm_result = dict(arm=arm, updates=events, editor=aggregate(calls), outcomes=outcomes,
                      shared_extraction=aggregate(extractor if needs_readings(arm) else []))
    write_once(folder/"predictions.json",arm_result)
    print("completed",arm,"errors",sum(e["failure"] is not None for e in events),
          "read_errors",sum(len(o["failures"]) for o in outcomes.values()),flush=True)
    return arm_result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    add_cli(cli)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--actor",choices=tuple(mp.HASHES),default="user_a")
    cli.add_argument("--release",action="store_true")
    cli.add_argument("--freeze",type=Path)
    cli.add_argument("--guide-limit",type=int,choices=obs.CAPACITIES,default=obs.MAX_GUIDE)
    cli.add_argument("--budget",choices=("cap","native"),default="cap")
    cli.add_argument("--observer",choices=focused.OBSERVERS,default="classic")
    cli.add_argument("--reader",choices=tuple(focused.READERS),default="legacy")
    cli.add_argument("--orders",choices=ORDERS,nargs="+",default=list(ORDERS))
    cli.add_argument("--arms",choices=(*ARMS,"extract"),nargs="+",required=True)
    args = cli.parse_args()
    if len(set(args.arms))!=len(args.arms) or len(set(args.orders))!=len(args.orders):
        cli.error("Do not repeat the same experiment")
    if args.actor!="user_a" and not (args.release and args.freeze):
        cli.error("Require --freeze and --release before holdout")
    if any(p.resolve().is_relative_to(obs.ROOT) for p in (args.out,args.root)):
        cli.error("Use separate external data and checkpoint directories")
    if args.out.exists() and not args.resume:
        cli.error("Choose a fresh run directory or use --resume")
    if args.out.exists() and any(next(args.out.rglob("*"+s),None) is not None
                                 for s in (".pending",".writing",".interrupted")):
        cli.error("Unfinished operation. Preserve it and review the costs instead of reissuing requests.")
    ident = identity(args)
    if args.freeze:
        meta = json.loads(args.freeze.read_bytes())
        fixed = {key:value for key,value in ident.items() if key!="archive"}
        matched_profiles = [p for p in meta["profiles"] if p["budget"]==args.budget and
                            meta["models"].get(p["model"])==ident["model"]]
        if (args.actor not in meta["actors"] or fixed not in meta["allowed"] or len(matched_profiles)!=1
                or not set(args.arms)<=set(matched_profiles[0]["arms"])):
            cli.error("Unregistered protocol")
    raw,probes = mp.load(args.root,actor=args.actor)
    views = tuple(obs.compact(s) for s in raw)
    ident.update(visible=digest([obs.render(s) for s in views]),probe_sha=digest([asdict(q) for q in probes]),
                 sessions=len(views),messages=sum(len(s.messages) for s in views),
                 original_chars=sum(len(obs.render(s)) for s in raw),view_chars=sum(len(obs.render(s)) for s in views))
    write_once(args.out/"config.json",ident)
    print("start",args.actor,len(views),len(probes),ident["view_chars"],args.arms,flush=True)
    with live(args.server,args.model,seed=args.seed,output=args.output) as chat:
        readings, extractor = (), []
        if any(needs_readings(a) or a=="extract" for a in args.arms):
            readings,extractor = extract(chat,args.out,views,args.observer)
        for arm in args.arms:
            if arm!="extract":
                run_arm(args,chat,arm,views,probes,readings,extractor)


if __name__=="__main__":
    main()
