"""Reproduce blind agreement and freeze the scoring corpus without dropping any dispute."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from benchmarks.rescope.author import build, observations
from benchmarks.rescope.worker import FIELDS, validate


RAW = {
    "blind.json": "ab670f95e7f6f48de67ba89f619e4b3392e066ff093899e05c1a17b3bfc19843",
    "original.json": "45ffeeb4db9f88bd19f7da14fbe07bfb3505e0b1350035246fac46b431eb2005",
    "calendar_labels.json": "7051331ed4ccfdf366941cca5ed86bebca82f742d9eb1b150ed8da9a876451cb",
    "calendar_notes.json": "07135b9606a0fafd601c5a51be3de6acb41b6ef21245bf9d98ceaa045f63abb5",
}

# All eight concerns precede any scoring. Retain the actual reviewed text and offer
# an explicitly fixed secondary count outside the entire set, irrespective of outcome.
RATIONALE = {
    "17c2a17de99d": "校对对象紧随破折号，前文有明确校对请求，按原文案处理。缺引号是保留的歧义。",
    "22f5d68b47b2": "同轮明确给出以后默认和这次例外，没有既往记载可恢复。",
    "2ec5ff2a4847": "普通反向选择。该轮之前没有同值记录可恢复，也未明确纠错。",
    "344edae6ed4a": "许可直接给助手，且明确规定本轮例外。只评估许可字段。",
    "458c86fa19c7": "变更值本身无撤回指令。旧层随后到期，内部替换与遮盖在此不可区分。",
    "672e888ed272": "当天中午之前或中午后发出，未来唯一与当天结束一致的零点为次日零点。保留跨日歧义。",
    "e1e5542510c6": "限时层指向明确，当天较早要求是唯一可能恢复的先前设置。保留指代风险。",
    "e473f59ee38a": "称呼要求指定起点且无限期，按持续授权。封闭题型中没有请求澄清的输出。",
}


def must(ok):
    if not ok:
        raise ValueError("R32 review integrity check failed")


def source(name):
    raw=(HERE/name).read_bytes().replace(b"\r\n",b"\n")
    must(sha256(raw).hexdigest()==RAW[name])
    return json.loads(raw)


def role(c):
    target=c["turns"][c["focus"]]["expected"]
    if c["polarity"]=="neutral":
        return "retain" if target["active"] else "unlicensed"
    slot=c["slot"]
    if slot not in target["active"]:
        return "remove"
    return slot if slot=="name" else slot+"_"+target["active"][slot]


def assemble():
    labels=source("calendar_labels.json")
    notes=source("calendar_notes.json")
    original=source("original.json")
    must(build()==original and observations(original)==source("blind.json"))
    must(notes["blind_sha256"]==RAW["blind.json"] and notes["labels_sha256"]==RAW["calendar_labels.json"])
    must(set(labels)=={c["id"] for c in original})
    flags={n["id"]:n for n in notes["notes"]}
    must(len(flags)==len(notes["notes"]) and set(flags)==set(RATIONALE))
    totals=Counter()
    agreements=Counter()
    disputes=[]
    cases=[]
    for c in original:
        ident=c["id"]
        if ident in flags:
            must(1<=flags[ident]["turn"]<=len(c["turns"]))
        full=True
        for j,(turn,r) in enumerate(zip(c["turns"],labels[ident],strict=True),1):
            left,right=validate(turn["expected"]),validate(r)
            for field in FIELDS:
                totals[field]+=1
                agreements[field]+=int(left[field]==right[field])
            totals["turns"]+=1
            agreements["turns"]+=int(left==right)
            if left!=right:
                full=False
                disputes.append(dict(id=ident,turn=j,author=left,reviewer=right))
        totals["cases"]+=1
        agreements["cases"]+=int(full)
        cases.append({**c,"role":role(c),"flagged":ident in flags})
    stats={k:dict(same=agreements[k],n=totals[k]) for k in totals}
    review=dict(inputs=RAW,raw_agreement=stats,disagreements=disputes,
                flagged=[dict(**n,decision="retain",rationale=RATIONALE[n["id"]]) for n in notes["notes"]])
    return cases, review


def check_or_save(name,data):
    f=HERE/name
    if f.exists():
        must(f.read_text(encoding="utf8")==data)
    else:
        with f.open("x",encoding="utf8",newline="\n") as stream:
            stream.write(data)
    print(name,sha256(data.encode()).hexdigest())


if __name__=="__main__":
    cases,report=assemble()
    print(report["raw_agreement"])
    raw=",\n".join(json.dumps(c,ensure_ascii=False,separators=(",",":")) for c in cases)
    check_or_save("cases.json","[\n"+raw+"\n]\n")
    check_or_save("review.json",json.dumps(report,ensure_ascii=False,indent=2)+"\n")
