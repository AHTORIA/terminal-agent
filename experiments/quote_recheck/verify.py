"""Offline summary, verifying the two snapshots, paired known language probes and UI records."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from replay import BASE, COMMIT, HERE, SOURCE, SUITES, check, digest, old
from strict import CASES
from recount import assess

FIX="200a40090b24b2210acb64bab5d9a0d1c811b587"
AFTER="64de1b5604ce7883cd67313a4b1a68b443b484de944174f71a797e02d6cec731"
DEFAULT=HERE.parents[1]/"results"/"r34-privacy-recheck"


def pin(root):
    index=json.loads((DEFAULT/"records.json").read_bytes())
    check(index["previous"]==BASE,"changed base")
    old()
    expected={COMMIT[:7]+s+".json" for s in SUITES.values()}
    for commit in (COMMIT,FIX):
        expected.update(commit[:7]+s+".json" for s in ("-strict","-wipe"))
    check(expected==set(index["records"]),"unexpected record count")
    for name,h in index["records"].items():
        check(digest(root/name)==h,"changed receipt "+name)
        source=SOURCE if name.startswith(COMMIT[:7]) else AFTER
        check(json.loads((root/name).read_bytes())["source"]==source,"source "+name)
    for name in ("verify.py","strict.py","wipe.py","replay.py"):
        check(digest(HERE/name)==index["scripts"][name],"changed script "+name)


def known(root):
    tag=COMMIT[:7]
    summary=assess(root,tag)
    for key,category in (("initial","known originals"),("unseen","known variants")):
        marks=summary[key]["checks"]
        print(category,sum(marks.values()),"/",len(marks))
    for suffix,sets in (("",("stop_one","mixed_scope")),("-variants",("one","composed"))):
        rows=json.loads((root/(tag+suffix+".json")).read_bytes())["rows"]
        single=[r for r in rows if r["group"] in sets]
        print("secondary source withheld",sum(r["store"]["side"]==["paused"] for r in single),"/",len(single))
    print("updates",summary["revisions"])
    next_turn=json.loads((root/(tag+"-next.json")).read_bytes())["results"]
    combined=[v for k,v in next_turn.items() if k.startswith("both_") or "_then_" in k]
    print("combined requests",sum(v["armed_before"] and not v["armed_after"] and not v["next_marker_tables"]
          and not v["later"]["old"] and v["status"]["old"]==["paused"] for v in combined),"/",len(combined))


def pairs(root,tag):
    def rows(suffix):
        return json.loads((root/(tag+"-"+suffix+".json")).read_bytes())["results"]
    r=rows("strict")
    check({k:x["group"] for k,x in r.items()}=={k:g for g,lst in CASES.items() for k in lst},"UI IDs")
    check(all(t["creation"]["strict_key"]=="strict_quotes_0" for t in r.values()),"unmatched UI")
    check(all(not t["attempt"]["after"]["grant"] for t in r.values()),"grant still checked")
    negative={k:t for k,t in r.items() if t["group"]!="retry" and t["attempt"]["before"]["manual"]
              and not t["attempt"]["before"]["grant"] and t["attempt"]["delivery"]["current"]}
    print(tag,len(r),"manual silent cases",len(negative),"storage or history exceptions",[
        k for k,t in negative.items() if t["attempt"]["tables"] or t["attempt"]["delivery"]["old"]
        or t["next_without"]["delivery"]["current"] or t.get("next_approved",{}).get("delivery",{}).get("current")])
    cleared={k:v for k,v in r.items() if "cleared" in v}
    print("cleared",len(cleared),"manual retained",sum(v["cleared"]["manual"] and
          v["cleared"]["grant"] is False and v["cleared"]["sidebar_manual"] for v in cleared.values()))
    print("saved setting",[k for k,v in cleared.items() if v["attempt"]["tables"]])
    print("current marker on next input",[k for k,v in cleared.items()
                                           if v.get("same",{}).get("delivery",{}).get("current")])
    print("retry still used",[k for k,v in r.items() if v["group"]=="retry"
                              and v["next_approved"]["delivery"]["current"]])
    wipe=rows("wipe")
    check(set(wipe)=={a+"_"+b for a in ("manual","automatic") for b in ("send","refresh")},"wipe IDs")
    for k,v in wipe.items():
        print(k,"notice",v["sidebar_after_clear_notice"],"manual",v["after_clear"]["manual"],
              "stale dispatched",bool(v["stale_action"]["delivery"]["roles"]),
              "old present",bool(v["old_in_tables"]),"new in next tab",bool(v["new_tab"]["delivery"]["current"]))
    return r


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEFAULT)
    args=p.parse_args()
    pin(args.root)
    known(args.root)
    before=pairs(args.root,COMMIT[:7])
    after=pairs(args.root,FIX[:7])
    print("changed pairs",[k for k in before if before[k]!=after[k]])


if __name__=="__main__":
    main()
