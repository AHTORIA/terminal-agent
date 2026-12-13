"""Locate LoCoMo losses without attributing semantics to an ADD's trigger index."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import json
from pathlib import Path

from mem0_score import read,locomo,evaluate,file_sha


def overlap(data,raw,extract):
    a,b=read(raw/"settings.json"),read(extract/"settings.json")
    if a["infer"] or not b["infer"] or a["smoke"] or b["smoke"]:
        raise ValueError("Use the real raw and infer runs")
    checks=("data","upstream","packages","bm25","experiment")
    # The raw arm never starts a service. Between these two exact digests
    # only Popen(executable=command[0]) in serve() changed (132f8f7).
    left,right=(dict(x["local"]) for x in (a,b))
    pins=left.pop("local_endpoint.py"),right.pop("local_endpoint.py")
    if left!=right or (pins[0]!=pins[1] and pins!=(
            "5b2aa59169e4f118533853f6c0b99eece9f6844994c0a6c7123186fd3d174dd7",
            "4dab2233f9942ad44c72115118c21e6a02532ec1d3f64d7cac984b846705b1db")):
        raise ValueError("Unreviewed code difference")
    if a["data"]!=file_sha(data) or any(a[k]!=b[k] for k in checks):
        raise ValueError("Different inputs")
    counts=defaultdict(Counter)
    for i,(history,questions,targets) in enumerate(locomo(data)):
        if i>=min(a["blocks"],b["blocks"]):
            break
        left,right=(read(d/f"block-{i:02d}.json") for d in (raw,extract))
        if len(questions)!=len(left["predictions"]) or len(history.texts)!=len(right["writes"]):
            raise ValueError("Incomplete block")
        if any(n!=1 for n in left["writes"]) or len(right["requests"])!=len(right["writes"]):
            raise ValueError("Misaligned write history")
        missing={j for j,n in enumerate(right["writes"]) if not n}
        clipped={j for j,call in enumerate(right["requests"]) if call["stop"]=="length"}
        for group in ("all",str(i)):
            counts[group].update(writes=len(right["writes"]),no_note=len(missing),
                                 capped=len(clipped),capped_no_note=len(missing&clipped))
        for x,y,gold in zip(left["predictions"],right["predictions"],targets,strict=True):
            if any(x[k]!=y[k] for k in ("bm25","dense","rrf")):
                raise ValueError("Uncontrolled document or question representation")
            if not gold.evidence or gold.abstain:
                continue
            ix={v:j for j,v in enumerate(gold.identifiers)}
            good={ix.get(k,-1) for k in gold.evidence}
            if -1 in good:
                tag="unresolvable"
            elif good&missing:
                tag="missing_trigger"
            else:
                tag="written"
            if missing&set(y["mem0"]):
                raise ValueError("Invalid ADD source")
            hits=[evaluate(gold,e["mem0"],locomo=True)["all10"] for e in (x,y)]
            pair=("both" if hits==[1,1] else "raw_only" if hits[0] else "infer_only" if hits[1] else "neither")
            for group in ("all",str(i)):
                c=counts[group]
                c["n"]+=1
                c[pair]+=1
                c[tag]+=1
                c[tag+"_"+pair]+=1
                c["duplicates"]+=int(len(y["mem0"])<10)
                c["raw_at_inferred_unique"]+=int(good<=set(x["mem0"][:len(y["mem0"])]))
                c["any_trigger_capped"]+=int(bool(good&clipped))
                c["missing_involves_capped_turn"]+=int(bool(good&clipped&missing))
                c["none_capped"]+=int(not good&clipped)
                if not good&clipped:
                    c["none_capped_raw"]+=hits[0]
                    c["none_capped_infer"]+=hits[1]
    return dict(kind="public LoCoMo retrieval audit, trigger coverage, exploratory",
                endpoints=pins,raw=file_sha(raw/"summary.json"),extracted=file_sha(extract/"summary.json"),groups=counts)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for key in ("data","raw","extract","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    result=overlap(args.data,args.raw,args.extract)
    body=(json.dumps(result,indent=2,sort_keys=True)+"\n").encode()
    if not args.out.exists():
        with args.out.open("xb") as out:
            out.write(body)
    if args.out.read_bytes().replace(b"\r\n",b"\n")!=body:
        raise ValueError("Different output")
    for k,v in result["groups"].items():
        print(k,dict(v))
