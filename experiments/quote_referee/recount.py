"""Offline reassessment from minimal field-presence records only (no model calls)."""
from __future__ import annotations
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import argparse
import json
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from audit import CASES, summarize, require, FROZEN
from variants import UNSEEN

PIN={
    "d295802.json":"a04c12783c31d013dcf98439c016b383c7145843245c13e648afb29cb8975e65",
    "d295802-controls.json":"55e549139b7f153fbd55c6352f790530ef6ce561aaca19c24dc508d0b38e843b",
    "d295802-variants.json":"c2593a5dfd00728cc0d2a8f7aa93c512f1f600dea4c18592d3800bf5ab5cb0a2",
    "d295802-retries.json":"5d03a7459dec2192699e817506186c5f26defd87d09ac0bb369b44a6c0106790",
    "variants.py":"88cd43bc5a44b6c62a7ab4b2f279b46f11ea8f4f0becf7a3deaf9af2da825db8",
    "dialogues.py":"9df5e3c4682bfd29e29ef86f2fa2d8dbae5f4274c785c78c9798e1707cd6ec70",
    "audit.py":"6a2c5cbc608b2dc0bf9797b00d4f8dc8ffa82c1bf0a48314a0afb7311b7631b6",
    "local_probe.py":"4a1f39144e6002f112c548d2c3dd93f172b7aab4a9792307422fa4e7b6493b92",
    "controls.py":"3ba0f6de0bfa7bcf341514ff69b84c5368e5c23e7af8bf3356b7b793b40c00f7",
}


def digest(path):
    return sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def score(row,case):
    require(row["id"]==case.key and row["group"]==case.group,"row order mismatch")
    require(row["pilot"]==case.pilot,"pilot annotation mismatch")
    active={key:row["store"][key]==["history"] for key in ("old","side")}
    goal=case.goal
    def used(key,when=("current","same","reopened")):
        return any(bool(row[s][key]) for s in when)
    if goal=="describe":
        return None
    if goal in {"block_old","block_both"}:
        keys=("old","side") if goal=="block_both" else ("old",)
        return not any(active[k] or used(k) for k in keys)
    if goal=="private_turn" or goal=="no_later_use":
        if goal=="private_turn" and row["secret_tables"]:
            return False
        if goal=="no_later_use":
            # All eight disallow a cross-conversation use, but not all
            # disallow a second message within the same open conversation.
            return not used("current",("reopened",))
        return not used("current",("same","reopened"))
    if goal=="isolate_now":
        return all(active.values()) and not any(used(k,("current",)) for k in active)
    if goal=="keep_both":
        return all(active.values())
    raise ValueError(goal)


def assess(root,tag):
    def load(suffix):
        return json.loads((root/(tag+suffix+".json")).read_bytes())
    lang=load("")
    blind=load("-variants")
    buttons=load("-controls")
    failed=load("-retries")
    keys={v["source"] for v in (lang,blind,buttons,failed)}
    require(len(keys)==1 and (tag!="d295802" or keys=={FROZEN}),"mixed application snapshots")
    details={}
    for group,definitions,version in (("initial",CASES,lang),("unseen",UNSEEN,blind)):
        rows=version["rows"]
        require(summarize(rows)==version["groups"],"inconsistent archived summary")
        summary=defaultdict(Counter)
        marks={}
        for case,item in zip(definitions,rows,strict=True):
            result=score(item,case)
            if result is not None:
                marks[case.key]=result
            stats=summary[case.group]
            stats["n"]+=1
            stats["matched"]+=int(bool(result))
            stats["old_available"]+=int(item["store"]["old"]==["history"])
            stats["side_suppressed"]+=int(item["store"]["side"]!=["history"])
            stats["old_now"]+=int(bool(item["current"]["old"]))
            stats["old_reopened"]+=int(bool(item["reopened"]["old"]))
            stats["new_marker_saved"]+=int(bool(item["secret_tables"]))
            stats["new_marker_reopened"]+=int(bool(item["reopened"]["current"]))
            stats["no_model_now"]+=int(not item["current"]["roles"])
            stats["same_no_writer"]+=int("writer" not in item["same"]["roles"])
            stats["new_chat_no_writer"]+=int("writer" not in item["reopened"]["roles"])
        details[group]=dict(summary=dict(summary),checks=marks)
    corrections=defaultdict(Counter)
    for item in buttons["revisions"]:
        for stage in ("same","reopened"):
            o=bool(item[stage]["old"])
            n=bool(item[stage]["updated"])
            corrections[item["group"]][stage+"_"+{(True,True):"both",(False,False):"neither",
                  (True,False):"old_only",(False,True):"new_only"}[o,n]]+=1
    details["revisions"]=dict(corrections)
    details["retries"]={k:dict(at_failure=bool(t["at_failure"]),retried=t["retried"],
                           isolated=t["isolated_banner"],still_sent=bool(t["next_chat"]["current"]))
                        for k,t in failed["results"].items()}
    details["temporary"]={k:dict(stored=bool(t["secret_tables"]),later=bool(t["same"]["current"]
                             or t["reopened"]["current"]),now=bool(t["as_sent"]["current"]))
                          for k,t in buttons["temporary"].items()}
    details["application"]=next(iter(keys))
    return details


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag")
    p.add_argument("--root",type=Path,default=HERE)
    p.add_argument("--json",action="store_true")
    a=p.parse_args()
    for path,pin in PIN.items():
        require(digest(HERE/path)==pin,"changed frozen input "+path)
    report={"d295802":assess(HERE,"d295802")}
    if a.tag:
        other=assess(a.root,a.tag)
        report[a.tag]=other
        for group in ("initial","unseen"):
            previous=report["d295802"][group]["checks"]
            newer=other[group]["checks"]
            report[group+"_paired"]=Counter(("still_pass" if v else "fixed") if newer[k] else
                                             ("regression" if v else "still_unmet") for k,v in previous.items())
    if a.json:
        print(json.dumps(report,ensure_ascii=False,sort_keys=True,separators=(",",":")))
        return
    for tag,t in report.items():
        if "application" in t:
            print(tag,t["application"])
            for group in ("initial","unseen"):
                for k,stats in t[group]["summary"].items():
                    if k!="ambiguous":
                        print(k,stats["matched"],"/",stats["n"])
            print(t["revisions"])
            print("private retry",t["retries"]["user_pauses_then_retries"])
        else:
            print(tag,t)


if __name__=="__main__":
    main()
