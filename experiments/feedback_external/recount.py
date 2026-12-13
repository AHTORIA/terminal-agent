"""Independent development recount. No calls to Controls or any other partition."""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

import stream

SOURCE = "5eb111e961efb7cda4812887ec1c3a099beb679899b2b7c6ba08ab7335705369"
RECEIPT = "df50c09b9272e37f1f50803cfc6343179cab018e280ae2a45bed78958e5471bb"
PARTS = ("all","first","after_day_two","last_seven","switch","after_switch_1_6")


def choose(method, trace, day):
    if method in ("listen","clarify"):
        return int(method=="clarify")
    if method in ("last","hint"):
        return int(bool(trace) and trace[-1][1]>0)
    return int(sum(v for i,v in trace if method=="cumulative" or day-i<=7)>0)


def replay(method, days):
    trace = [[],[]]
    for day,(moves,cues,_) in enumerate(days):
        yield tuple(choose(method,trace[c],day) for c in (0,1))
        for positive,indices,hint in cues:
            chosen = indices
            if method=="last":
                chosen = (indices[-1],)
            if method=="hint":
                chosen = (indices[-1] if hint is None else hint,)
            for j in chosen:
                c,a = moves[j]
                trace[c].append((day,Fraction(1 if positive==bool(a) else -1,len(chosen))))


def verify():
    folder = Path(__file__).resolve().parent
    receipt = (folder/"dev_receipt.json").read_text(encoding="utf8").encode()
    code = (folder/"stream.py").read_text(encoding="utf8").encode()
    if sha256(receipt).hexdigest()!=RECEIPT or sha256(code).hexdigest()!=SOURCE:
        raise ValueError("Different receipt or source")
    reference = json.loads(receipt)["metrics"]
    observed = {}
    for _,scene,days in stream.users("dev"):
        for method in ("listen","clarify","last","hint","cumulative","week"):
            predictions = list(replay(method,days))
            for c in (0,1):
                switch = -999
                for t,(current,(_,_,truth)) in enumerate(zip(predictions,days,strict=True)):
                    if t and truth[c]!=days[t-1][2][c]:
                        switch = t
                    for name in (scene,"all"):
                        tally = observed.setdefault((name,method),Counter())
                        if t and current[c]!=predictions[t-1][c]:
                            tally["flip"] += 1
                            tally["steady_flip"] += int(switch!=t)
                        windows = (True,t==0,t>1,t>=25,t==switch,1<=t-switch<=6)
                        for part,yes in zip(PARTS,windows,strict=True):
                            if yes:
                                tally[part] += int(truth[c]==current[c])
                                tally[part+"_n"] += 1
    for (name,method),stats in observed.items():
        row = reference[name]["methods"][method]
        if (row["prediction_changes"],row["changes_during_stability"])!=(stats["flip"],stats["steady_flip"]):
            raise ValueError("Change count mismatch")
        for part in PARTS:
            result = row["by"][part]
            if (result["correct"],result["n"])!=(stats[part],stats[part+"_n"]):
                raise ValueError("Invalid prequential counter")
    if len(observed)!=30:
        raise ValueError("Missing development scenarios")
    print("Verified 180 development counts and denominators plus 60 change counts using exact fractions.")


if __name__=="__main__":
    verify()
