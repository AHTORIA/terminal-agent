"""R17X descriptive developer checks only. This program has no held-out input option."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import stream
import comparator

SOURCE = {"stream.py":"f94568e3e69eb53db2f24feb5bcc8a43e573fb8198debd30e6122a27f9a74dab",
          "comparator.py":"19d06ee838042d28fd989b17058469e5f75c759f3f880a34f43ad3b0b44019bd"}
GROUPS = ("D0","D1","D2","D3","D4")
PERIODS = ("all","first","post_first","switch","recovery_1_7","last_7")
NAMES = ("listen","clarify")+comparator.KEYS


def encode(x):
    return (json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False)+"\n").encode()


def digest(x):
    return sha256(x).hexdigest()


def forecast(days):
    public = tuple((m,cues) for m,cues,_ in days)
    out = comparator.predict(public)
    if set(out)!=set(comparator.KEYS):
        raise ValueError("Unexpected comparator set")
    out.update(listen=[(0,0)]*len(days),clarify=[(1,1)]*len(days))
    for choices in out.values():
        if type(choices) is not list or len(choices)!=len(days):
            raise ValueError("Missing forecasts")
        for pair in choices:
            if type(pair) is not tuple or len(pair)!=2 or any(type(x) is not int or x not in (0,1) for x in pair):
                raise ValueError("Invalid prediction")
    return out


def log_diagnostics(total,moves,cues):
    total["days"] += 1
    total["moves"] += len(moves)
    total["cues"] += len(cues)
    total["silent"] += int(not cues)
    total["positive"] += sum(y for y,_,_ in cues)
    total["multi_index"] += sum(len(ids)>1 for _,ids,_ in cues)
    total["hint"] += sum(h is not None for _,_,h in cues)
    visible = {moves[i] for _,ids,_ in cues for i in ids if len(ids)==1}
    for c in (0,1):
        actions = {(c,0),(c,1)}
        total["context_present"] += int(any(ctx==c for ctx,_ in moves))
        total["both_observed"] += int(actions.issubset(set(moves)))
        total["both_singletons"] += int(actions.issubset(visible))


def aggregate(entries):
    total = Counter()
    hits = {k:Counter() for k in NAMES}
    for days,pred in entries:
        since = [-100,-100]
        for t,(moves,cues,truth) in enumerate(days):
            log_diagnostics(total,moves,cues)
            for c in (0,1):
                switch = t>0 and truth[c]!=days[t-1][2][c]
                if switch:
                    since[c] = t
                windows = ["all","first" if t==0 else "post_first"]
                if switch:
                    windows.append("switch")
                if 1<=t-since[c]<=7:
                    windows.append("recovery_1_7")
                if t>=len(days)-7:
                    windows.append("last_7")
                total.update(windows)
                total["steps"] += int(t>0)
                total["stable_steps"] += int(t>0 and not switch)
                for k in NAMES:
                    if pred[k][t][c]==truth[c]:
                        hits[k].update(windows)
                    if t>0 and pred[k][t][c]!=pred[k][t-1][c]:
                        hits[k]["changes"] += 1
                        hits[k]["stable_changes"] += int(not switch)
    result = {}
    for k,h in hits.items():
        result[k] = dict(changes=h["changes"],stable_changes=h["stable_changes"],
                         by={w:dict(correct=h[w],n=total[w],
                                    accuracy=round(h[w]/total[w],8) if total[w] else None) for w in PERIODS})
    return dict(people=len(entries),counts=dict(total),methods=result)


def report():
    code = {k:digest((HERE/k).read_text(encoding="utf8").encode()) for k in
            ("stream.py","comparator.py","dev_check.py","test_bias.py","PROTOCOL.md")}
    if any(code[k]!=v for k,v in SOURCE.items()):
        raise ValueError("Unrecognized pre-score source")
    rows = list(stream.users("dev"))
    if (len({u for u,_,_ in rows})!=40 or any(len(d)!=42 for _,_,d in rows) or
            Counter(g for _,g,_ in rows)!=Counter({g:8 for g in GROUPS})):
        raise ValueError("Unexpected cohort")
    predictions = [forecast(days) for _,_,days in rows]
    joined = [(tag,days,out) for (_,tag,days),out in zip(rows,predictions,strict=True)]
    metrics = {g:aggregate([(d,p) for key,d,p in joined if g in ("all",key)]) for g in GROUPS+("all",)}
    return dict(version=stream.VERSION,scope="synthetic-dev-only",source=code,
                dev_digest=digest(encode(rows)),predict_digest=digest(encode(predictions)),metrics=metrics)


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--create"]):
        raise ValueError("Only the development check is supported")
    target = HERE/"dev_receipt.json"
    proof = report()
    output = encode(proof)
    if sys.argv[1:] == ["--create"] and not target.exists():
        with target.open("xb") as f:
            f.write(output)
    if target.read_text(encoding="utf8").encode()!=output:
        raise ValueError("Code or development receipt changed")
    print("Synthetic dev",proof["dev_digest"])
    print("Predictions",proof["predict_digest"])
    print("Aggregate receipt",digest(output))
