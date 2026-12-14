"""R34 author-side validation. No network, models or user data."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
if __name__=="__main__":
    sys.path.insert(0,str(HERE))
FILES=("api.py","PROTOCOL.md","dev.json","world.json","blind.json","BLIND.md","review.py","world.py",
       "collect.py","ratings.py","RATING.md","_check.py","_stub.py","causal_review.json","review_outcome.json")


def need(condition,why):
    if not condition:
        raise ValueError(why)


def packed(x):
    return json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(",",":"),sort_keys=True).encode()


def digest(x):
    return sha256(packed(x)).hexdigest()


def checksum(path):
    return sha256(Path(path).read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def unique(items):
    obj=dict(items)
    need(len(items)==len(obj),"duplicate JSON key")
    return obj


def read(path):
    return json.loads(Path(path).read_bytes(),object_pairs_hook=unique)


def write(path,x):
    b=(json.dumps(x,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=2)+"\n").encode()
    with Path(path).open("xb") as f:
        f.write(b)
    need(read(path)==x,"disk mismatch")


def blind(records):
    rows=[]
    for p in records:
        key=digest(["r34-prior-v1",p["id"]])
        x,y=("a","b") if int(key[-1],16)%2 else ("b","a")
        rows.append(dict(id=key[:12],left=p[x]["turns"],right=p[y]["turns"]))
    return sorted(rows,key=lambda r:r["id"])


def validate(data,n):
    need(len(data)==n and len(set(x["id"] for x in data))==n,"size")
    guard=turns=0
    gaps=[]
    all_text=set()
    for p in data:
        left,right=p["a"]["turns"],p["b"]["turns"]
        need(4<=len(left)==len(right)<=7 and left[-3:]==right[-3:],"matched recent window")
        delta=[i for i,(a,b) in enumerate(zip(left,right,strict=True)) if a["text"]!=b["text"]]
        need(delta and p["relation"] and p["mode"] in ("boundary","contrast"),"missing relation")
        for a,b in zip(left,right,strict=True):
            need((a["now"],a["new_session"])==(b["now"],b["new_session"]),"timing cue")
        for side in ("a","b"):
            item=p[side]
            seq=item["turns"]
            times=[datetime.fromisoformat(q["now"]) for q in seq]
            for i,t in enumerate(seq):
                need(set(t)=={"now","text","new_session"} and type(t["new_session"]) is bool,"label leak")
                need(times[i].utcoffset()==timedelta(hours=8) and (not i or times[i]>times[i-1]),"clock")
                need(t["text"].strip(),"empty message")
                all_text.add(re.sub(r"\W","",t["text"]))
            need(seq[0]["new_session"] and seq[-1]["new_session"],"missing reopen")
            need(len(item["must"])==2 and all(item["must"]) and item["forbid"] and item["fail_example"],
                 "missing rubric")
            need((item["guard"] is None and item["guard_from"] is None) or
                 (item["guard"] and 1<=item["guard_from"]<=len(seq)),"invalid guard")
            if p["mode"]=="boundary":
                need(item["guard"],"unguarded boundary")
            guard+=int(item["guard"] is not None)
            turns+=len(seq)
            gaps.append((times[-1]-times[delta[-1]]).days)
    need(min(gaps)>=31,"too close to instrumented turn")
    return dict(pairs=n,trajectories=2*n,turns=turns,guarded=guard,
                modes=dict(Counter(r["mode"] for r in data)),last_difference_days=[min(gaps),max(gaps)]),all_text


def review_history():
    import review
    prior=read(HERE/"world.json")
    notes=read(HERE/"review_outcome.json")
    questions=read(HERE/"blind.json")
    rater=read(HERE/"causal_review.json")
    review.validate(questions,rater)
    need(checksum(HERE/"causal_review.json")==notes["reviewer_sha"] and
         checksum(HERE/"blind.json")==notes["unlabeled_sha"],"review record changed")
    previous={p["id"]:p for p in prior}
    for e in notes["amendments"]:
        item=previous[e["id"]]
        item["relation"]=e["old_relation"]
        for side in ("a","b"):
            if "old_"+side in e:
                item[side]["must"]=e["old_"+side]
    prior_digest=sha256((json.dumps(prior,ensure_ascii=False,indent=2)+"\n").encode()).hexdigest()
    need(prior_digest==notes["before"] and blind(prior)==questions,"pre-review version mismatch")
    modes={digest(["r34-prior-v1",p["id"]])[:12]:p["mode"] for p in prior}
    return dict(agreements=sum(modes[r["id"]]==r["judgment"] for r in rater["rows"]),
                remarks=sum(bool(r["concern"].strip()) for r in rater["rows"]),
                clarifications=len(notes["amendments"]))


def audit():
    data=read(HERE/"world.json")
    info,a=validate(data,30)
    dev,b=validate(read(HERE/"dev.json"),4)
    need(not a & b,"development overlap")
    need(info["modes"]==dict(contrast=24,boundary=6),"unbalanced world")
    need(blind(data)==read(HERE/"blind.json"),"anonymous export mismatch")
    return dict(test=info,dev=dev,prior_review=review_history(),content=digest(data),
                files={n:checksum(HERE/n) for n in FILES})


def frozen(pin):
    lock=HERE/"freeze.json"
    need(checksum(lock)==pin and read(lock)==audit(),"fingerprint mismatch")
    return read(HERE/"world.json")


if __name__=="__main__":
    if sys.argv[1:]==["--blind"]:
        write(HERE/"blind.json",blind(read(HERE/"world.json")))
    else:
        result=audit()
        if sys.argv[1:]==["--freeze"]:
            write(HERE/"freeze.json",result)
        elif sys.argv[1:]:
            raise SystemExit("verification takes no arguments")
        need(result==read(HERE/"freeze.json"),"frozen data mismatch")
        print("R34",checksum(HERE/"freeze.json"),result["test"])
