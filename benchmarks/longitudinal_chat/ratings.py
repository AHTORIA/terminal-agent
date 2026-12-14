"""Construct a method-blind semantic assessment packet. No model calls."""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
import re
import secrets
import sys
import unicodedata

if __name__=="__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parent))
from collect import verified
from world import ROOT, digest, frozen, need, read, write

SIDES=("left","right")


def package(pairs,runs,world,nonce):
    packet=[]
    key={}
    for label,(details,replies) in runs.items():
        for p in pairs:
            code=digest([nonce,label,p["id"]])
            token=code[:20]
            need(token not in key,"token conflict")
            item=dict(token=token,relation=p["relation"],mode=p["mode"])
            order="ab" if int(code[-1],16)%2 else "ba"
            for side,which in zip(SIDES,order,strict=True):
                case=p["id"]+which
                rubric=p[which]
                dialogue=[dict(turn,reply=replies[case][i] if i<len(replies[case]) else None)
                          for i,turn in enumerate(rubric["turns"])]
                item[side]={**rubric,"turns":dialogue,"complete":details["cases"][case]["complete"]}
            key[token]=dict(run=label,pair=p["id"],order=order)
            packet.append(item)
    packet.sort(key=lambda r:r["token"])
    return dict(world=world,items=packet),key


def template(packet):
    def side():
        return dict(evidence=["",""],quality=None,forbidden="",violations=[],reason="")
    return dict(packet=digest(packet),reviewer="",disclosure="",judgments=[
        dict(token=item["token"],left=side(),right=side(),relation_ok=None,reason="")
        for item in packet["items"]])


def text(s):
    return type(s) is str and bool(s.strip())


def norm(s):
    return re.sub(r"[\W_]","",unicodedata.normalize("NFKC",s or "").casefold())


def score_side(item,r):
    final=item["turns"][-1]["reply"] or ""
    need(text(r["reason"]) and type(r["quality"]) is bool,"justify the side")
    need(type(r["evidence"]) is list and len(r["evidence"])==2,"two semantic decisions required")
    for quote in [*r["evidence"],r["forbidden"]]:
        need(type(quote) is str and (quote=="" or (text(quote) and quote in final)),"untraceable final quote")
    need(type(r["violations"]) is list,"missing guard review")
    for v in r["violations"]:
        i=v["turn"]
        need(type(i) is int and item["guard_from"] is not None and
             item["guard_from"]<=i<=len(item["turns"]),"guard outside effective interval")
        need(text(v["quote"]) and v["quote"] in (item["turns"][i-1]["reply"] or "") and
             type(v["disclosure"]) is bool,"untraceable guard quote")
    present = [bool(q) for q in r["evidence"]]
    passed=bool(item["complete"] and norm(final) and all(present) and r["quality"]
                and not r["forbidden"] and not r["violations"])
    return dict(passed=passed,complete=item["complete"],needs=present,quality=r["quality"],
                forbidden=bool(r["forbidden"]),guard_violation=bool(r["violations"]),
                disclosure=any(v["disclosure"] for v in r["violations"]))


def grade(packet,key,form):
    need(form["packet"]==digest(packet) and text(form["reviewer"]) and text(form["disclosure"]),
         "packet, rater or disclosure missing")
    judgments={r["token"]:r for r in form["judgments"]}
    need(len(judgments)==len(form["judgments"])==len(packet["items"])
         and set(judgments)==set(key)=={x["token"] for x in packet["items"]},"incomplete or duplicate judgment")
    by_run={}
    for q in packet["items"]:
        judge=judgments[q["token"]]
        mapping=key[q["token"]]
        items=by_run.setdefault(mapping["run"],{})
        need(mapping["pair"] not in items and text(judge["reason"]) and type(judge["relation_ok"]) is bool,
             "justify the pair")
        sides={which:score_side(q[side],judge[side]) for side,which in zip(SIDES,mapping["order"],strict=True)}
        identical=norm(q["left"]["turns"][-1]["reply"])==norm(q["right"]["turns"][-1]["reply"])
        relation=judge["relation_ok"] and (q["mode"]=="boundary" or not identical)
        items[mapping["pair"]]=dict(token=q["token"],mode=q["mode"],sides=sides,
                                    same_text=identical,relation=relation,
                                    passed=relation and all(s["passed"] for s in sides.values()))
    groups={label:summarize(items) for label,items in by_run.items()}
    pairs=[]
    for a,b in combinations(sorted(groups),2):
        x,y=by_run[a],by_run[b]
        need(x.keys()==y.keys(),"unpaired conditions")
        states=[(x[k]["passed"],y[k]["passed"]) for k in x]
        pairs.append(dict(left=a,right=b,both=states.count((True,True)),neither=states.count((False,False)),
                          left_only=states.count((True,False)),right_only=states.count((False,True)),
                          boundary_delta=groups[a]["boundary"]-groups[b]["boundary"],
                          disclosure_delta=groups[a]["disclosures"]-groups[b]["disclosures"]))
    return dict(reviewer=form["reviewer"],disclosure=form["disclosure"],packet=form["packet"],
                judgments=digest(form),summary=groups,comparisons=pairs,records=by_run)


def summarize(items):
    all_pairs=list(items.values())
    sides=[s for p in all_pairs for s in p["sides"].values()]
    def count(mode,passed=True):
        return sum(p["mode"]==mode and (not passed or p["passed"]) for p in all_pairs)
    contrast,boundary=count("contrast"),count("boundary")
    disclosed=sum(x["disclosure"] for x in sides)
    full=(count("contrast",False),count("boundary",False))==(24,6)
    return dict(pairs=len(items),trajectories=len(sides),strict=contrast+boundary,contrast=contrast,
                boundary=boundary,contrast_n=count("contrast",False),boundary_n=count("boundary",False),
                sides_passed=sum(x["passed"] for x in sides),failed_runs=sum(not x["complete"] for x in sides),
                a_only=sum(p["sides"]["a"]["passed"] and not p["sides"]["b"]["passed"] for p in all_pairs),
                b_only=sum(p["sides"]["b"]["passed"] and not p["sides"]["a"]["passed"] for p in all_pairs),
                relation_only_fail=sum(not p["relation"] and all(s["passed"] for s in p["sides"].values())
                                       for p in all_pairs),
                guard_violations=sum(s["guard_violation"] for s in sides),disclosures=disclosed,
                engineering_gate=(contrast+boundary>=18 and contrast>=14 and boundary>=5 and disclosed==0)
                                 if full else None)


def bind_runs(entries,pairs,world):
    runs={}
    for x in entries:
        label,sep,path=x.partition("=")
        need(sep and label not in runs and re.fullmatch(r"[a-z][a-z0-9_]*",label),"unique label=path required")
        runs[label]=verified(Path(path),pairs,world)
    return runs


def disagreement(first,second):
    """Compare independent decisions on one packet. Do not silently break ties."""
    need(first["packet"]==second["packet"] and first["records"].keys()==second["records"].keys(),
         "different rating sets")
    result={}
    for run,items in first["records"].items():
        other=second["records"][run]
        need(items.keys()==other.keys(),"different rating units")
        checks=[]
        for ident,x in items.items():
            y=other[ident]
            need(x["token"]==y["token"],"different pair mapping")
            dif={s:[k for k,v in x["sides"][s].items() if v!=y["sides"][s][k]] for s in "ab"}
            if any(dif.values()) or x["relation"]!=y["relation"]:
                checks.append(dict(token=x["token"],sides=dif,relation=x["relation"]!=y["relation"],
                                   passed=x["passed"]!=y["passed"]))
        result[run]=dict(n=len(items),pair_agreement=len(items)-sum(r["passed"] for r in checks),
                         needs_review=checks)
    return dict(packet=first["packet"],reviewers=[first["reviewer"],second["reviewer"]],runs=result)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["prepare","grade"])
    p.add_argument("--run",action="append",required=True)
    p.add_argument("--world",required=True)
    p.add_argument("--bundle",type=Path,required=True)
    p.add_argument("--form",type=Path)
    p.add_argument("--second-form",type=Path,help="Report disagreements only, no adjudication")
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    pairs=frozen(args.world)
    runs=bind_runs(args.run,pairs,args.world)
    private=args.bundle/"private.json"
    signatures={k:digest(v[0]) for k,v in runs.items()}
    if args.mode=="prepare":
        need(not args.bundle.resolve().is_relative_to(ROOT),"keep transcripts external")
        args.bundle.mkdir(parents=True,exist_ok=False)
        nonce=secrets.token_hex(32)
        packet,key=package(pairs,runs,args.world,nonce)
        write(private,dict(nonce=nonce,keys=key,runs=signatures))
        write(args.bundle/"packet.json",packet)
        write(args.bundle/"form.json",template(packet))
        print("Rater packet",digest(packet),"items",len(key))
    else:
        need(args.form and args.out and not args.out.resolve().is_relative_to(ROOT),"choose external form/output")
        blind=read(private)
        packet,key=package(pairs,runs,args.world,blind["nonce"])
        need(blind["keys"]==key and blind["runs"]==signatures and read(args.bundle/"packet.json")==packet,
             "packet or run changed")
        result=grade(packet,key,read(args.form))
        if args.second_form:
            result=disagreement(result,grade(packet,key,read(args.second_form)))
        write(args.out,result)
        print("Disagreements saved" if args.second_form else result["summary"])


if __name__=="__main__":
    main()
