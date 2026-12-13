"""Permutation stress test, no terminal answers or expert labels required.

Raw alternative choice and consumed polarity can differ. A missing claim can never
be a pair of matching decisions. Preserve all marked slots, even when both fail.
"""
import argparse
import json
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from compare import compare, digest, read, require, aligned, load_ratings, stats, HERE, mp, obs, focused, ABSENT


def balanced(table):
    return sum(table[k].get(k,0)/sum(table[k].values()) for k in ("+","-"))/2


def agreement(forward,reverse):
    require(len(forward)==len(reverse),"Mismatched slots")
    counts=Counter(zip(forward,reverse))
    common=sum(v for (a,b),v in counts.items() if ABSENT not in (a,b))
    return dict(n=len(forward),common=common,
                same=sum(v for (a,b),v in counts.items() if a==b!=ABSENT),
                transitions=[[a,b,v] for (a,b),v in sorted(counts.items())])


def report(root,left,right):
    dirs=[left,right]
    metas=[read(r/"config.json") for r in dirs]
    require([v.get("observer") for v in metas]==["criteria","criteria_reverse"],"Expected V3 pair")
    require({k:v for k,v in metas[0].items() if k!="observer"}==
            {k:v for k,v in metas[1].items() if k!="observer"},"Non-order intervention")
    # Verifies release, public input projection, responses, action anchors and usable readings.
    tables=[compare(root,d) for d in dirs]
    sessions=tuple(map(obs.compact,mp.load(root,actor="user_a")[0]))
    keys=[(i,j) for i,s in enumerate(sessions) for j,_ in enumerate(obs.actions(s))]
    ref=[[v[0] for v in load_ratings(HERE/f"rater_{n}.json",keys)] for n in ("a","b")]
    rows=[[],[]]
    raw,decoded,polarity,domain,passes,packets=[([],[]) for _ in range(6)]
    for side,d in enumerate(dirs):
        for i,s in enumerate(sessions):
            rec=read(d/"signals"/f"{i:03}.json")
            reading=focused.extract_reading(s,rec["value"],metas[side]["observer"])
            rows[side].extend(aligned(s,reading,True))
            job=focused.observation(s)
            if not job.focus:
                continue
            ballot=focused.criteria.ballot(job,bool(side))
            pick=(rec["value"] or {}).get("desired",ABSENT)
            raw[side].append(pick)
            decoded[side].append(ballot.get(pick,pick))
            polarity[side].append(reading.stance if rec["value"] else ABSENT)
            domain[side].append(reading.domain if rec["value"] else ABSENT)
            passes[side].append(reading.usable)
            packets[side].append(digest(rec["http"]))
    common=stats(ref,[a if a==b else ABSENT for a,b in zip(*rows,strict=True)])
    common["balanced_signed_recall"]=balanced(common["confusion"])
    switches=sum(a!=b and x==y and x in ("A","B","C") for a,b,x,y in zip(*decoded,*raw,strict=True))
    return dict(setting="public synthetic user_a; paired calls; same-family model ratings; not human truth",
                input_sha256=metas[0]["visible"],model=metas[0]["model"],ratings=tables[0]["ratings"],
                audit=digest(packets),runs=[dict(observer=r["observer"],domain=r["domain"],
                        signed=r["usable_action_polarity"],
                        balanced_signed_recall=balanced(r["usable_action_polarity"]["confusion"]),
                        usage=read(d/"verified.json")["usage"]) for r,d in zip(tables,dirs,strict=True)],
                all_slots=agreement(*rows),decisions=agreement(*decoded),verdict=agreement(*polarity),
                letter=agreement(*raw),same_letter_changed_option=switches,domain=agreement(*domain),
                passed_both=sum(a and b for a,b in zip(*passes)),consensus=common)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","forward","reverse","out"):
        p.add_argument("--"+k,type=Path,required=True)
    args=p.parse_args()
    r=report(args.root,args.forward,args.reverse)
    raw=(json.dumps(r,sort_keys=True,indent=2)+"\n").encode()
    if args.out.is_file():
        require(args.out.read_bytes()==raw,"Report changed")
    else:
        with args.out.open("xb") as h:
            h.write(raw)
    print("actions",r["all_slots"]["n"],"same verdict",r["verdict"]["same"],
          "same letter but different option",r["same_letter_changed_option"])
    for run in r["runs"]:
        print(run["observer"],run["domain"],"hits",run["signed"]["hits"],
              "balanced",run["balanced_signed_recall"])
    print("both",r["consensus"]["hits"],r["consensus"]["balanced_signed_recall"])


if __name__=="__main__":
    main()
