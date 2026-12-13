"""Offline referee. Default action is source/registration only. No model or network imports."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if __name__ == "__main__":
    sys.path.insert(0,str(HERE))
from ledger import HEX, audit_job, digest, direct, expense, fingerprint, inventory, read, sumcost, unique
from rules import ARMS, BUDGETS, ITEMS, MODELS, ORDERS, PEOPLE, check, decision, matrix

PIN = "301a60eaed5b28ca376ead892ec6645bfa2202c82a3c2bd6ec0b451c0736a655"
PROTOCOL = "27815a8536901adea997234b78f7eb03d6eac9f61e427375b70d7002453c222d"
LAUNCHER = "1f101e283b98ca3bb0694d14b79efe107dd957773177110c41e4de5a212489f5"
CONDITION = "deepseek_deepseek-v4-flash/nanobot_file_memory"


def textsha(path):
    return sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def registration():
    plan = read(ROOT/"experiments/procedure_suite/registered.json",PIN)
    check(textsha(ROOT/"research/PRE_RELEASE_R14.md")==PROTOCOL, "protocol changed")
    check(plan["format"]=="R14P-3" and tuple(plan["actors"])==PEOPLE and plan["seeds"]==[1729]
          and tuple(plan["orders"])==ORDERS, "not the registered trial")
    check(plan["profiles"]==[dict(model=m,budget=b,arms=list(ARMS[b])) for m in MODELS for b in BUDGETS],
          "condition matrix differs")
    check(len(set(plan["models"].values()))==2 and len(plan["allowed"])==4, "model identity")
    for path,ref in plan["controls"].items():
        check(textsha(ROOT/"experiments"/path)==ref, "control source changed")
    for ident,profile in zip(plan["allowed"],plan["profiles"],strict=True):
        check(ident["model"]==plan["models"][profile["model"]] and ident["cap"]==profile["budget"]
              and ident["condition"]==CONDITION and ident["ctx"]==12288 and ident["temp"]==0
              and ident["observer"]=="anchored" and ident["reader"]=="menu" and ident["guide_limit"]==6144
              and ident["output"]==1536 and ident["read_limit"]==160 and ident["seed"]==1729, "plan limits")
        for path,ref in ident["code"].items():
            check(digest((ROOT/path).read_text(encoding="utf8"))==ref, "algorithm source changed")
        check(textsha(ROOT/"experiments/procedure/native.py")==ident["harness"]
              and textsha(ROOT/"experiments/local_endpoint.py")==ident["server_config"], "backend source changed")
    return plan


def schedule(source):
    """Read only the public plan columns defining 99 histories and the five early cutoffs."""
    content = source.splitlines()
    check(content.count("steps:")==1, "bad steps block")
    events = {}
    for line in content[content.index("steps:")+1:]:
        if line.startswith("- step_id: "):
            name = line.split(": ",1)[1]
            check(name not in events, "duplicate step")
            fields = events[name] = {}
        elif match := re.fullmatch(r"  (placeholder|stage_policy|kind): ([a-z_]+)",line):
            check(events and match[1] not in fields, "bad plan field")
            fields[match[1]]=match[2]
    early, counts, force = {}, 0, []
    for name,fields in events.items():
        check(set(fields)=={"placeholder","stage_policy","kind"} and fields["placeholder"] in ("true","false"),
              "incomplete schedule")
        if name in ITEMS:
            check(fields["stage_policy"]=="discard" and fields["placeholder"]=="false"
                  and fields["kind"]==("pre_event_probe" if name.startswith("pre") else "final_probe"),
                  "probe updated history")
            early[name]=counts
        else:
            forced = fields["kind"]=="forced_event"
            check((forced or fields["kind"]=="accumulation") and fields["stage_policy"]=="commit"
                  and re.fullmatch(r"evolv_\d{2}" if forced else r"acc_\d{3}",name), "bad history")
            if fields["placeholder"]=="false":
                if forced:
                    force.append(counts)
                counts+=1
    check(counts==99 and set(early)==set(ITEMS), "wrong schedule size")
    cuts=[early[x] for x in ITEMS]
    check(sorted(cuts[:5])==force and cuts[5:]==[99]*28, "history leakage or missing change")
    return cuts


def released_data(data, actor, reference):
    """No transcript reads. Stream only 33 adjudication members and the one plan."""
    location=direct(data/(actor+".tar.gz"))
    check(fingerprint(location)==reference, "archive changed")
    prefix = actor+"/"+CONDITION+"/"
    plan_name = prefix+"session/run_plan.yaml"
    wanted={prefix+"round_1/judge_input/"+k+"/ground_truth.json":k for k in ITEMS}
    wanted[plan_name]="plan"
    fields={}
    with tarfile.open(location,mode="r|gz") as f:
        for member in f:
            if member.name in wanted:
                key=wanted[member.name]
                check(key not in fields and member.isfile() and 0<member.size<2_000_000,"invalid archive member")
                fields[key]=f.extractfile(member).read().decode("utf8")
    check(len(fields)==34 and fingerprint(location)==reference, "archive inventory")
    cuts=schedule(fields.pop("plan"))
    labels={k:json.loads(v,object_pairs_hook=unique) for k,v in fields.items()}
    return matrix(labels,actor),cuts


def sequence(plan):
    for actor in PEOPLE:
        for p,identity in zip(plan["profiles"],plan["allowed"],strict=True):
            m,b=p["model"],p["budget"]
            yield f"{actor}--{m}--{b}--s1729", actor, m, b, dict(identity,archive=plan["archives"][actor])


def timeline(logs, names):
    """Check launch.py's serial attempt ledger. No stdout parsing."""
    if not (logs/"matrix.started").exists() and not (logs/"matrix.finished").exists():
        # Registration permits other serialized launchers. Never infer chronology from scores.
        return dict(verified=False, reason="matrix ledger absent, review independent start/exit logs")
    start = read(logs/"matrix.started")
    finish = read(logs/"matrix.finished")
    check(start["jobs"]==list(names) and start["plan"]==finish["plan"]==PIN and
          start["launcher"]==LAUNCHER and HEX.fullmatch(start["commands"]), "launch metadata changed")
    last = datetime.fromisoformat(start["start"])
    seconds = {}
    for key in names:
        opened=read(logs/(key+".started"))
        closed=read(logs/(key+".exit"))
        check(opened["plan"]==PIN and closed["code"]==0 and closed["log"]==fingerprint(logs/(key+".log")),
              "interrupted or changed attempt")
        begin=datetime.fromisoformat(opened["start"])
        stop=datetime.fromisoformat(closed["end"])
        check(last<=begin<=stop, "overlap or wrong matrix order")
        seconds[key]=(stop-begin).total_seconds()
        last=stop
    check(last<=datetime.fromisoformat(finish["end"]), "early finish")
    return dict(verified=True,command_digest=start["commands"],durations=seconds)


def repeats(report):
    """Compare the three unchanged controls across cap/native. Never pool their results."""
    rows={}
    for who in PEOPLE:
        for model in MODELS:
            controls={}
            for arm in ("none","last","k_advice"):
                cap, native = (report["reports"][f"{who}--{model}--{b}--s1729"]["algorithms"][arm]
                               for b in BUDGETS)
                controls[arm] = {order:sum(x!=y for x,y in zip(
                    cap["outcomes"][order]["choices"],native["outcomes"][order]["choices"],strict=True))
                    for order in ORDERS}
            rows[who+"_"+model]=controls
    return rows


def receipt(proof, report, proof_sha, report_sha):
    check(HEX.fullmatch(proof_sha) and HEX.fullmatch(report_sha), "expected previously recorded pins")
    check(fingerprint(proof)==proof_sha and fingerprint(report)==report_sha, "pin mismatch")
    check(not proof.with_name(proof.name+".pending").exists(), "scoring still pending")
    claim=proof.with_name(proof_sha+".started")
    completion=proof.with_name(proof_sha+".released.json")
    check(claim.read_text(encoding="utf8")==PIN, "missing scoring claim")
    check(read(completion)==dict(plan_sha256=PIN, proof_sha256=proof_sha, report_sha256=report_sha),
          "not a completed unified release")


def validate(args,plan):
    check(args.released, "post-release authorization required")
    receipt(args.proof,args.report,args.proof_sha,args.report_sha)
    proof=read(args.proof,args.proof_sha)
    report=read(args.report,args.report_sha)
    jobs=list(sequence(plan))
    names=[j[0] for j in jobs]
    check(proof["plan_sha256"]==report["plan_sha256"]==PIN and report["proof_sha256"]==args.proof_sha
          and set(proof["jobs"])==set(report["reports"])==set(names), "partial or foreign release")
    runs=direct(args.study/"runs")
    check({p.name for p in runs.iterdir()}==set(names), "incomplete or extra jobs")
    timing=timeline(direct(args.study/"logs"),names)
    all_files={}
    features={}
    # Verify every completion and checkpoint before the first archive member.
    for key, actor, model, budget, ident in jobs:
        folder=runs/key
        summary=report["reports"][key]
        job=proof["jobs"][key]
        check(set(summary["algorithms"])==set(job["arms"])==set(ARMS[budget])
              and summary["archive"]==ident["archive"] and job["sessions"]==99 and job["slots_per_order"]==33
              and summary["scorer_sha256"]==plan["controls"]["procedure_replay/score.py"], "incomplete job")
        files=all_files[key]=inventory(folder)
        check(digest(files)==job["files_sha256"] and
              all(arm+"/predictions.json" in files for arm in ARMS[budget]), "checkpoint hash mismatch")
        cfg=read(folder/"config.json",files["config.json"])
        check(all(cfg[k]==v for k,v in ident.items()), "identity mismatch")
        projection={k:cfg[k] for k in ("visible","probe_sha","sessions","messages","original_chars","view_chars")}
        check(features.setdefault(actor,projection)==projection, "inconsistent actor projection")
    results={}
    scores=defaultdict(lambda:defaultdict(dict))
    for actor in PEOPLE:
        info,cuts=released_data(direct(args.study/"data"),actor,plan["archives"][actor])
        for key,who,m,b,_ in jobs:
            if actor!=who:
                continue
            result=audit_job(runs/key,all_files[key],proof["jobs"][key],report["reports"][key],b,info,cuts)
            results[key]=result
            for arm,s in result["arms"].items():
                counts=s["both"]["counts"]
                scores[m,b][arm][actor]=dict(psa=counts["psa"][0],pet=counts["pet"][0],windows=s["windows"],
                                            errors=sum(s["editor_failures"].values()))
    totals={k:sumcost(r[k] for r in results.values()) for k in ("logical","physical")}
    for k,v in totals.items():
        expense(proof[k],v)
    receipt(args.proof,args.report,args.proof_sha,args.report_sha)
    check(all(inventory(runs/key)==files for key,files in all_files.items()),"checkpoint changed during audit")
    return dict(plan_sha=PIN,proof_sha=args.proof_sha,report_sha=args.report_sha,launch=timing,
                repeat_disagreements=repeats(report),jobs=results,totals=totals,conclusions=decision(scores))


def main():
    parser=ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="mode",required=True)
    sub.add_parser("plan")
    after=sub.add_parser("after-release")
    after.add_argument("--released",action="store_true",required=True)
    for key in ("study","proof","report","out"):
        after.add_argument("--"+key,type=Path,required=True)
    for key in ("proof-sha","report-sha"):
        after.add_argument("--"+key,required=True)
    args=parser.parse_args()
    plan=registration()
    print("plan",PIN,"jobs",len(list(sequence(plan))),"conditions",3*sum(len(p["arms"]) for p in plan["profiles"]))
    if args.mode=="after-release":
        check(not args.out.exists() and not args.out.resolve().is_relative_to(ROOT), "choose fresh external output")
        summary=validate(args,plan)
        with args.out.open("x",encoding="utf8",newline="\n") as f:
            json.dump(summary,f,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)
            f.write("\n")
        check(read(args.out)==summary, "output verification failed")
        print("verified",fingerprint(args.out),summary["conclusions"]["verdict"])


if __name__=="__main__":
    main()
