"""Independent, local scoring. Keep prompts, policies and user text out of exports."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import interface as obs
import focused
import mempabench as mp


def digest(v):
    return sha256(json.dumps(v,ensure_ascii=False,separators=(",",":"),sort_keys=True).encode()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def evidence(row,stage,cap,system=None,user=None,scheme=None):
    require(row["stage"]==stage and row["cap"]==cap,"Wrong transport stage or cap")
    require(cap is None or len(row["http"])<=cap,"Excess HTTP requests")
    if not row["error"]:
        require(row["value"] is not None and row["http"] and row["http"][-1]["http"]==200,
                "Result has no successful transport")
    if scheme is not None:
        for request in row["http"]:
            if "schema_digest" in request:
                require(request["schema_digest"]==digest(scheme),"Unexpected schema or option order")
    if system is not None:
        expected = digest([{"role":"system","content":system},{"role":"user","content":user}])
        for request in row["http"]:
            require(request["stage"]==stage and request["prompt_digest"]==expected,
                    "Wire prompt contains unexpected content")


def totals(calls):
    return dict(attempts=len(calls),http_200=sum(c["http"]==200 for c in calls),
                complete_usage=sum(type(c.get("input")) is int and type(c.get("output")) is int for c in calls),
                prompt=sum(c.get("input") or 0 for c in calls),output=sum(c.get("output") or 0 for c in calls),
                seconds=round(sum(c.get("ms",0) for c in calls)/1000,3),
                finish=dict(Counter(str(c.get("stop")) for c in calls)))


def calls_for(logs, usage):
    actual = totals(logs)
    for k in ("attempts","http_200","prompt","output","finish"):
        require(actual[k]==usage[k],"Transport mismatch")
    return actual


def check_reader(run,q,answer,guide,order,reader="legacy"):
    probe = mp.Probe(q.cutoff,q.context,q.attribute,q.options[::-1],q.opening) if order=="reverse" else q
    key,system,prompt,fmt,limit = focused.choose_call(probe,guide,reader)
    signature = digest(key)
    require(signature==answer["key"] and digest(guide)==answer["guide_sha"],"Reader consumed wrong history")
    row = read(run/"reads"/(signature+".json"))
    require(row["key"]==signature and row["stage"]=="read" and len(row["http"])<=1,"Reader inconsistency")
    evidence(row,"read",1,system,prompt,fmt)
    require(all((req.get("output") or 0)<=limit for req in row["http"]),"Reader exceeded output limit")
    parsed = row["value"]
    if parsed is not None:
        obs.decode(json.dumps(parsed),fmt)
    require((parsed or {}).get("choice")==answer["choice"],"Stored choice changed")
    require((parsed or {}).get("domain")==answer["domain"],"Stored context changed")
    return row["http"]


def common_choices(forward, reverse):
    """The canonical setting must agree on both menus. Never count two errors as a hit."""
    return [a if a == b else None for a, b in zip(forward, reverse, strict=True)]


def score(run, root, actor, arms):
    require(not any(next(run.rglob("*"+s),None) is not None
                    for s in (".writing",".pending",".interrupted")),"Unresolved transport costs")
    meta = read(run/"config.json")
    require(meta["archive"]==mp.HASHES[actor] and meta["raw"]==mp.REVISION,"Wrong archive")
    opts=focused.options(meta.get("observer","classic"),meta.get("reader","legacy"))
    capacity=meta.get("guide_limit",obs.MAX_GUIDE)
    require(type(capacity) is int and capacity in obs.CAPACITIES,"Invalid guide capacity")
    require(meta.get("read_limit",48)==opts["read_limit"],"Invalid reader limit")
    raw,probes = mp.load(root,actor=actor)
    require(digest([asdict(q) for q in probes])==meta["probe_sha"],"Probe digest differs")
    views = tuple(obs.compact(s) for s in raw)
    require(digest([obs.render(s) for s in views])==meta["visible"],"Input projection differs")
    report,signals,extractor,physical = {},[],[],{}
    if any(obs.needs_readings(arm) for arm in arms):
        v = read(run/"verified.json")
        for i,s in enumerate(views):
            row=read(run/"signals"/f"{i:03}.json")
            key,system,prompt,fmt=focused.extract_call(s,opts["observer"])
            require(row["key"]==digest(key),"Wrong observation")
            evidence(row,"extract",1,system,prompt,fmt)
            physical[f"extract/{i}"] = row["http"]
            extractor.extend(row["http"])
            signals.append(focused.extract_reading(s,row["value"],opts["observer"]))
        require([asdict(r) for r in signals]==v["readings"],"Extraction drift")
        calls_for(extractor,v["usage"])
    staged = {}
    for arm in arms:
        folder = run/arm
        row = read(folder/"predictions.json")
        require(row["arm"]==arm and list(sorted(row["outcomes"]))==sorted(meta["orders"]),"Arm mismatch")
        require(arm in obs.ARMS,"Unregistered arm")
        requires = obs.needs_readings(arm)
        require(not requires or len(signals)==len(views),"Signal count")
        cost = calls_for(extractor if requires else [],row["shared_extraction"])
        editor,states,flags = [],{0:obs.BASE},Counter()
        expected = tuple(obs.schedule(arm,views,probes,signals))
        require(len(row["updates"])==len(expected),"Unexpected edit schedule")
        for item,(prefix,kind,payload) in zip(row["updates"],expected,strict=True):
            end=item["after"]
            require(end==prefix,"Edit applied at wrong time")
            event=read(folder/"edits"/f"{end:03}.json")
            require(end>max(states) and end<=len(views),"Nonchronological editor")
            require(event["stage"]=="edit" and len(event["http"])==item["attempted"],"Update accounting")
            allowed = None if meta["cap"]=="native" else max(0,len(views)-len(editor))
            require(event["cap"]==allowed,"Wrong cap")
            last=states[max(states)]
            require(event["key"]==digest([arm,kind,last,payload]),"Wrong edit inputs")
            if kind=="plain":
                evidence(event,"edit",allowed,obs.EDIT,"Current guide:\n"+last+"\n\nNew records:\n"+payload)
            else:
                evidence(event,"edit",allowed)
                if event["http"]:
                    from first_message import expected as first_message
                    if "guide_limit" in meta:
                        body=first_message(last,kind,payload,include_body=True,seed=meta["seed"],output=meta["output"])
                        require(digest(body)==event["http"][0]["body"],"Wrong first optimizer configuration")
                        expected_messages=digest(body["messages"])
                    else:
                        expected_messages=first_message(last,kind,payload)
                    require(expected_messages==event["http"][0]["prompt_digest"],"Unexpected initial LangMem request")
            failure=event["error"]
            if not failure and not obs.accepted(event["value"],capacity):
                failure="over_capacity" if isinstance(event["value"],str) and event["value"].strip() else "empty"
            require(failure==item["failure"],"Wrong editor failure classification")
            physical[f"{arm}/edit/{end}"] = event["http"]
            editor.extend(event["http"])
            choice=last if item["failure"] else event["value"]
            require(digest(choice)==item["new_hash"] and (last!=choice)==item["changed"],"Carry-forward error")
            require(choice and choice.strip() and len(choice)<=capacity,"Invalid policy")
            states[end]=choice
            for c in event["http"]:
                if c.get("schema")=="GeneralResponse":
                    flags[str(c.get("update_bit"))+"/"+str(c.get("produced_text"))]+=1
        if meta["cap"]=="cap":
            require(len(editor)<=len(views),"Budget exceeded")
        measurements = dict(extraction=cost,editor=calls_for(editor,row["editor"]),
                            changes=sum(k["changed"] for k in row["updates"]),
                            editor_errors=dict(Counter(z["failure"] for z in row["updates"] if z["failure"])),
                            editor_windows=len(row["updates"]),update_flag_and_text=dict(flags),outcomes={})
        predictions={}
        for order,trial in row["outcomes"].items():
            readers, indexed = [],[]
            require(len(trial["choices"])==len(probes),"Wrong probe count")
            predictions[order] = []
            for q,answer in zip(probes,trial["choices"]):
                n=q.cutoff
                if arm in obs.logging_policy.ARMS:
                    # A deterministic logging-only policy must not depend on menu order.
                    alt=mp.Probe(q.cutoff,q.context,q.attribute,q.options[::-1],q.opening)
                    guide=obs.logging_policy.guide(arm,q,views[:n])
                    require(guide==obs.logging_policy.guide(arm,alt,views[:n]),"Unstable logging control")
                elif arm=="fewshot":
                    guide=obs.retrieval(views[:n],q,capacity=capacity)
                elif arm=="facts":
                    guide=obs.retrieval(views[:n],q,facts=[r.fact for r in signals[:n]],capacity=capacity)
                elif requires and not (arm.startswith("signal_") or arm=="pid_prompt"):
                    guide=obs.guide(obs.typed(signals[:n],arm))
                else:
                    guide=states[max(k for k in states if k<=n)]
                http=check_reader(run,q,answer,guide,order,opts["reader"])
                readers.extend(http)
                physical[answer["key"]]=http
                value=answer["choice"]
                predictions[order].append(value)
                indexed.append(q.options.index(value) if value in q.options else -1)
            staged[arm,order]=predictions[order]
            measurements["outcomes"][order]=dict(reader=calls_for(readers,trial["reader"]),
                                                  choices=indexed, digest=digest(trial))
        if len(predictions)==2:
            measurements["order_sensitive"] = sum(a!=b for a,b in zip(predictions["forward"],predictions["reverse"]))
        report[arm]=measurements
    require(len(report)==len(arms),"Duplicate result")
    # No label file can be consulted before every requested arm and order
    # has completed its independent checkpoint and transport audit.
    for (arm,order), predictions in staged.items():
        report[arm]["outcomes"][order]["metrics"]=mp.score(root,predictions,actor=actor)
    for arm, row in report.items():
        if set(row["outcomes"]) == {"forward", "reverse"}:
            # Reuse the *same* scorer and the same pairs. Disagreements are
            # deliberately masked here, not treated as failed reader calls.
            union = common_choices(staged[arm, "forward"], staged[arm, "reverse"])
            counts = mp.score(root, union, actor=actor)
            if counts is not None:  # In preflight the label resolver is a no-op.
                row["both_orders"] = counts["counts"]
    return dict(archive=mp.HASHES[actor],run=meta,algorithms=report,
                setting="local model, synthetic public archive, fixed off-policy replay",
                reasons=dict(Counter(s.reason for s in signals)),facts=sum(bool(s.fact) for s in signals),
                distinct_http_for_selected=totals([r for part in physical.values() for r in part]),
                scorer_sha256=sha256(Path(__file__).read_bytes().replace(b"\r\n",b"\n")).hexdigest())


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--actor",choices=tuple(mp.HASHES),default="user_a")
    cli.add_argument("--release",action="store_true")
    cli.add_argument("--run",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--arms",nargs="+",required=True)
    args=cli.parse_args()
    if args.actor!="user_a" and not args.release:
        cli.error("Explicit --release required before scoring the reserved actors")
    if any(not k.replace("_","").isalnum() for k in args.arms):
        cli.error("Malformed arm")
    report=score(args.run,args.root,args.actor,args.arms)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    body=(json.dumps(report,sort_keys=True,indent=2)+"\n").encode()
    if args.out.exists():
        require(args.out.read_bytes()==body,"Use a new export location")
    else:
        with args.out.open("xb") as target:
            target.write(body)
    print("confirmed",report["distinct_http_for_selected"],report["reasons"])
    for k,v in report["algorithms"].items():
        print(k,v["editor"]["attempts"],v["editor_errors"],v.get("order_sensitive"),
              [w["metrics"]["counts"] for w in v["outcomes"].values()])


if __name__=="__main__":
    main()
