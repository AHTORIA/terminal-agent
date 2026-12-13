"""Paired reader-length sensitivity on ALL frozen user_a development policies.

Changes only the reader's completion allowance. Even correct and short answers
are re-run. No editing, no extraction and no outcome-based retry. All variants
are fixed before the first local reader call. Keep local checkpoints private.
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import replay as rp
import score as audit
from replay import focused, obs, mp, digest, file_sha
from score import require, read

OLD="legacy"
NEW="roomy"
ACTOR="user_a"


def verify_original(folder,root):
    declared={p.name for p in folder.iterdir() if (p/"predictions.json").exists()}
    require(declared and declared<=set(obs.ARMS),"No complete registered methods")
    # No probes are scored until all revised readings exist. Reconstruct both
    # the schedules and actual wire messages using the independent auditor.
    with patch.object(mp,"score",lambda *a,**k:None):
        source=audit.score(folder,root,ACTOR,sorted(declared))
    meta=source["run"]
    require(meta.get("reader",OLD)==OLD and meta.get("observer","classic")=="classic" and
            set(meta["orders"])==set(obs.ORDERS) and meta["output"]==512 and meta["cap"]=="cap",
            "Expected original cap-limited development run")
    return source


def jobs(source,folder,root):
    raw,probes=mp.load(root,actor=ACTOR)
    views=tuple(map(obs.compact,raw))
    signals=tuple(obs.Reading(**z) for z in read(folder/"verified.json")["readings"])
    cases={}
    slots={}
    for arm in source["algorithms"]:
        trial=read(folder/arm/"predictions.json")
        states={0:obs.BASE}
        for edit in trial["updates"]:
            end=edit["after"]
            event=read(folder/arm/"edits"/f"{end:03}.json")
            states[end]=event["value"] if not edit["failure"] else states[max(states)]
        for order in obs.ORDERS:
            keys=[]
            for i,q in enumerate(probes):
                r=mp.Probe(q.cutoff,q.context,q.attribute,q.options[::-1],q.opening) if order=="reverse" else q
                guide=rp.read_guide(arm,r,views,signals,states)
                key,system,prompt,fmt,limit=focused.choose_call(r,guide,NEW)
                base=focused.choose_call(r,guide,OLD)
                require(base[1:4]==(system,prompt,fmt) and limit>base[4],"Not a pure length change")
                item=trial["outcomes"][order]["choices"][i]
                old=digest(base[0])
                require(old==item["key"] and digest(guide)==item["guide_sha"],"Source changed")
                slots[arm,order,i]=old
                cases[old]=(key,system,prompt,fmt,limit)
                keys.append(old)
    require(set(cases)=={p.stem for p in (folder/"reads").glob("*.json")},"Unattributed old request")
    return probes,cases,slots


def execute(cases,args):
    with rp.live(args.server,args.model,seed=args.seed,output=args.output) as chat:
        for i,old in enumerate(sorted(cases),start=1):
            key,system,prompt,fmt,limit=cases[old]
            rp.frozen_call(args.out/"reads"/(old+".json"),key,
                           lambda m:rp.structured(m,system,prompt,fmt,limit),chat,"read",1)
            if i%50==0:
                print("re-read",i,"of",len(cases),flush=True)


def compare(old,new):
    def chosen(row):
        return (row["value"] or {}).get("choice")
    def outcome(a,b):
        if a["error"]:
            return "both_invalid" if b["error"] else "recovered"
        if b["error"]:
            return "lost"
        return "same" if chosen(a)==chosen(b) else "different"
    return dict(Counter(outcome(a,b) for a,b in zip(old,new,strict=True)))


def validate(oldroot,newroot,cases):
    require(not any(next(newroot.rglob("*"+s),None) for s in (".writing",".pending",".interrupted")),
            "Incomplete reader ledger")
    for root in (oldroot,newroot):
        require({p.name for p in (root/"reads").iterdir()}=={k+".json" for k in cases},
                "Missing or unexpected reader result")
    old,new={},{}
    for token,(key,system,prompt,fmt,limit) in cases.items():
        a=old[token]=read(oldroot/"reads"/(token+".json"))
        b=new[token]=read(newroot/"reads"/(token+".json"))
        require(a["key"]==token and b["key"]==digest(key),"Inconsistent pair")
        audit.evidence(b,"read",1,system,prompt,fmt)
        require(len(b["http"])==1 and b["http"][0].get("output_limit")==limit
                and (b["http"][0].get("output") or 0)<=limit,"Wrong completion limit")
        for row in (a,b):
            require((row["value"] is None)==bool(row["error"]),"Inconsistent read")
            if row["value"] is not None:
                obs.decode(json.dumps(row["value"]),fmt)
    return old,new


def measures(source,root,probes,slots,old,new):
    def answer(z):
        return (z["value"] or {}).get("choice")
    def summarize(t):
        return audit.totals([h for z in t for h in z["http"]])
    report=dict(study="public synthetic user_a, local model, matched reader-only length intervention",
                old=focused.READERS[OLD],new=focused.READERS[NEW],distinct_old=summarize(old.values()),
                distinct_new=summarize(new.values()),distinct_pairs=compare(old.values(),new.values()),
                n=len(old),algorithms={})
    for arm in source["algorithms"]:
        conditions={}
        choices=[]
        for order in obs.ORDERS:
            keys=[slots[arm,order,i] for i in range(len(probes))]
            before,after=([t[k] for k in keys] for t in (old,new))
            predictions=list(map(answer,after))
            conditions[order]=dict(matrix=compare(before,after),
                    new=audit_result(mp.score(root,predictions)),old=audit_result(mp.score(root,list(map(answer,before)))),
                    usage=summarize(after),choices=[q.options.index(a) if a in q.options else -1
                                                   for q,a in zip(probes,predictions,strict=True)])
            choices.append(predictions)
        report["algorithms"][arm]=dict(outcomes=conditions,order_sensitive=sum(x!=y for x,y in zip(*choices)))
    return report


def audit_result(m):
    return dict(counts=m["counts"],invalid=m["invalid"])


def main():
    cli=ArgumentParser(description=__doc__)
    rp.add_cli(cli)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--report",type=Path,required=True)
    cli.add_argument("--run-local",action="store_true")
    args=cli.parse_args()
    require(not args.out.resolve().is_relative_to(obs.ROOT) and
            not args.source.resolve().is_relative_to(args.out.resolve()) and
            not args.out.resolve().is_relative_to(args.source.resolve()),"Use separate private checkpoints")
    require(not args.run_local or not args.out.exists() or args.resume,"Pass --resume explicitly")
    original=verify_original(args.source,args.root)
    current=rp.config(args)
    for k in ("model","server","seed","temp","output","ctx","langmem_commit","packages","server_config"):
        require(original["run"][k]==current[k],"Changed original setting "+k)
    probes,cases,slots=jobs(original,args.source,args.root)
    receipt=dict(model=current,source=digest(original),cases=digest(sorted(cases)),
                 code={p.name:file_sha(p) for p in (Path(__file__),Path(rp.__file__),
                              Path(audit.__file__),Path(obs.__file__),Path(focused.__file__))})
    if args.run_local:
        rp.write_once(args.out/"config.json",receipt)
        execute(cases,args)
    require(read(args.out/"config.json")==receipt,"Source or analysis changed")
    old,new=validate(args.source,args.out,cases)
    result=measures(original,args.root,probes,slots,old,new)
    rp.write_once(args.report,dict(**result,receipt=receipt))
    print("verified",result["n"],result["distinct_pairs"])


if __name__=="__main__":
    main()
