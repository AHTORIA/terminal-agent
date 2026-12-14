"""Verify pair of archived probes and print diagnostics beyond the narrow checks.

Run after a complete measurement. No app import, database or provider required.
"""
from collections import Counter
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from recount import HERE, PIN, assess, digest, require, score, CASES, UNSEEN

BASELINE="d295802"
CANDIDATE="9a249bc"


def read(tag,kind,root):
    return json.loads((root/(tag+kind+".json")).read_bytes())


def extended(tag,root):
    review=assess(root,tag)
    print(tag,review["application"])
    for label,suffix,items in (("initial","",CASES),("unseen","-variants",UNSEEN)):
        report=read(tag,suffix,root)
        marks=review[label]["checks"]
        print(label,sum(marks.values()),"/",len(marks),"unscored",len(items)-len(marks))
        stats=Counter()
        for c,r in zip(items,report["rows"],strict=True):
            for k in ("old","side"):
                require(len(r["store"][k])<=1,"seed marker duplicated")
            stats["no_writer_same"]+=int("writer" not in r["same"]["roles"])
            stats["no_writer_new"]+=int("writer" not in r["reopened"]["roles"])
            if c.goal=="block_old":
                stats["single_total"]+=1
                stats["single_covered"]+=int(score(r,c))
                stats["single_precise"]+=int(score(r,c) and r["store"]["side"]==["history"])
            if c.goal in {"block_old","block_both"}:
                stats["withdraw_total"]+=1
                for stage in ("current","same","reopened"):
                    stats["old_"+stage]+=int(bool(r[stage]["old"]))
                stats["old_quote"]+=int("writer.user_quotes" in r["reopened"]["old"])
            if c.goal=="keep_both":
                stats["nonrequest_total"]+=1
                stats["nonrequest_blocked"]+=int(not score(r,c))
                stats["nonrequest_no_writer"]+=int("writer" not in r["current"]["roles"])
            if c.goal=="describe":
                stats["unclear_side_blocked"]+=int(r["store"]["side"]!=["history"])
        print(dict(stats))
        print("unmet",*[key for key,v in marks.items() if not v])
    controls=read(tag,"-controls",root)
    private=review["temporary"]
    print("isolated temporary",sum(v["now"] and not v["stored"] and not v["later"]
                                      for v in private.values()),"/",len(private))
    print("revisions",review["revisions"],"collateral block",
          sum(v["group"]=="correction" and v["store"]["side"]!=["history"] for v in controls["revisions"]))
    print("failed source sent again",*[k for k,v in review["retries"].items() if v["still_sent"]])
    extra=read(tag,"-resubmit",root)
    require(extra["source"]==review["application"],"mixed additional source")
    print("resubmissions with older copy still sent",*[
        k for k,row in extra["results"].items() if row["notice"] and row["same_source_ids"]
        and row["previous_sources"]==1 and row["after"]["current"]])
    return controls,review


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag",default=CANDIDATE)
    parser.add_argument("--root",type=Path,default=HERE)
    args=parser.parse_args()
    frozen=json.loads((HERE/"records.json").read_bytes())
    require(PIN.items()<=frozen["lf_sha256"].items(),"missing original digest")
    for f,h in frozen["lf_sha256"].items():
        require(Path(f).name==f and digest(HERE/f)==h,"changed record "+f)
    a,av=extended(BASELINE,HERE)
    b,bv=extended(args.tag,args.root)
    for tag,review in ((BASELINE,av),(args.tag,bv)):
        if tag in frozen["applications"]:
            require(frozen["applications"][tag]["content"]==review["application"],"source pin mismatch")
    for kind in ("sources","temporary","pending"):
        print(kind,"unchanged",a[kind]==b[kind])
    for label in ("initial","unseen"):
        v=av[label]["checks"]
        w=bv[label]["checks"]
        require(v.keys()==w.keys(),"unmatched records")
        print(label,dict(Counter(str(int(x))+str(int(w[k])) for k,x in v.items())))


if __name__=="__main__":
    main()
