"""Seen R32 cases for post-release diagnostics only. Never runs frozen registration."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from benchmarks.rescope.scoring import score, digest
from experiments.standing_eval.candidate import Profile


def check(cases):
    rows, replies, issues = [], [], []
    for item in cases:
        profile=Profile()
        current=[]
        fault=None
        try:
            for j,turn in enumerate(item["turns"]):
                pred=None
                status="skipped"
                if not fault:
                    try:
                        pred=profile.step(**{k:turn[k] for k in ("text","now","new_session")})
                        status="ok"
                        replies.append(bool(profile.last_reply))
                    except Exception as exc:
                        fault=dict(phase="turn",kind=type(exc).__name__,turn=j)
                        status="failed"
                current.append(dict(prediction=pred,status=status))
                if status=="ok" and pred["active"].get("care")=="allow" and \
                        turn["expected"]["active"].get("care")!="allow":
                    issues.append([item["id"],j+1])
        finally:
            profile.close()
        rows.append(dict(id=item["id"],turns=current,error=fault))
    outcome=score(cases,rows)
    first=next(x for x in outcome["cases"] if x["id"]=="c6198ecc50b8")
    old=json.loads((ROOT/"results/r32/candidate.json").read_bytes())["receipts"]
    baseline=score(cases,old)
    paired={k:[a["id"] for a,b in zip(outcome["cases"],baseline["cases"],strict=True)
               if a["strict"]==ok and b["strict"]!=ok]
            for k,ok in (("gain",True),("loss",False))}
    return dict(diagnostic_only=True,seen_cases=True,receipts_sha256=digest(rows),
                false_allow_1based=issues,repaired_pause=first["turn_ok"],
                nonempty_fixed_draft=sum(replies),**paired,
                scores={k:v for k,v in outcome.items() if k not in ("cases","by")},rows=rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():
        raise SystemExit("Choose a fresh output file")
    start=time.monotonic()
    result=check(json.loads((ROOT/"benchmarks/rescope/cases.json").read_bytes()))
    with args.out.open("x",encoding="utf-8",newline="\n") as f:
        print(json.dumps(result,ensure_ascii=False,sort_keys=True,separators=(",",":")),file=f)
    print("Seen, never a holdout",result["receipts_sha256"],"s",round(time.monotonic()-start,2))
    print("pause",result["repaired_pause"],"false allow",result["false_allow_1based"],
          "gain",len(result["gain"]),"loss",result["loss"])
    for field in ("strict","joint","turns","reopen","care_active_deny","unlicensed_storage",
                  "missing_state","extra_state","no_prediction","worker_fault_cases"):
        print(field,result["scores"][field])
    if (not all(result["repaired_pause"]) or result["false_allow_1based"]
            or result["scores"]["no_prediction"]["count"] or result["scores"]["worker_fault_cases"]):
        raise SystemExit(1)


if __name__=="__main__":
    main()
