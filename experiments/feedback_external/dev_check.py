"""Development only. Every prediction is committed before exposing the current observations."""
from __future__ import annotations

from collections import Counter, deque
from hashlib import sha256
import json
from pathlib import Path
import sys

HOME = Path(__file__).resolve().parent
sys.path.insert(0,str(HOME))
import stream

METHODS = ("listen", "clarify", "last", "hint", "cumulative", "week")
PERIODS = ("all", "first", "after_day_two", "last_seven", "switch", "after_switch_1_6")


def encoded(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",",":"), allow_nan=False)
            + "\n").encode()


class Controls:
    """No IDs, scenario, labels, clock or policy-specific interface."""
    def __init__(self):
        self.last = [0,0]
        self.hint = [0,0]
        self.sums = [0,0]
        self.week = deque(maxlen=7)

    def predict(self):
        return dict(listen=(0,0), clarify=(1,1), last=tuple(self.last), hint=tuple(self.hint),
                    cumulative=tuple(int(s>0) for s in self.sums),
                    week=tuple(int(sum(v[c] for v in self.week)>0) for c in range(2)))

    def observe(self, moves, cues):
        totals = [0,0]
        for ok, indices, hinted in cues:
            for state, i in ((self.last,indices[-1]), (self.hint,indices[-1] if hinted is None else hinted)):
                c,a = moves[i]
                state[c] = a if ok else 1-a
            # Least common multiple of 1 through 5 avoids floating-point tie artifacts.
            units = 60//len(indices)
            for i in indices:
                c,a = moves[i]
                totals[c] += units if a == int(ok) else -units
        self.week.append(tuple(totals))
        for c in range(2):
            self.sums[c] += totals[c]


def predict_stream(observations):
    controller = Controls()
    sequence = []
    for moves,cues in observations:
        sequence.append(controller.predict())
        controller.observe(moves,cues)
    return sequence


def validate_dev(rows):
    if len(rows)!=32 or len({uid for uid,_,_ in rows})!=32:
        raise ValueError("Incorrect development cohort")
    if Counter(tag for _,tag,_ in rows) != {"D0":8,"D1":8,"D2":8,"D3":8}:
        raise ValueError("Unexpected scenario counts")
    for uid,tag,days in rows:
        if len(days)!=32 or type(days) is not tuple or len(uid)!=24:
            raise ValueError("Invalid sequence")
        for day in days:
            stream._check(day)
        flips = sum(x!=y for (_,_,prev),(_,_,now) in zip(days,days[1:])
                    for x,y in zip(prev,now))
        if flips != int(tag=="D2"):
            raise ValueError("Invalid development dynamics")


def rates(k,n):
    return {"n":n,"correct":k,"accuracy":round(k/n,8) if n else None}


def summary(batch):
    accounting = Counter()
    accurate = {k:Counter() for k in METHODS}
    flips, false_flips = Counter(),Counter()
    actor_count = 0
    for _,_,days in batch:
        actor_count += 1
        # Separate calls, so the controls never receive a Day tuple with truth in it.
        predictions = predict_stream(tuple((m,c) for m,c,_ in days))
        prior = None
        elapsed = [None,None]
        for d, ((moves,cues,truth), predicted) in enumerate(zip(days,predictions,strict=True)):
            accounting["days"] += 1
            accounting["moves"] += len(moves)
            accounting["cues"] += len(cues)
            accounting["silent_days"] += int(not cues)
            for ok,indices,hint in cues:
                accounting["approved"] += int(ok)
                accounting["ambiguous"] += int(len(indices)>1)
                accounting["hinted"] += int(hint is not None)
                accounting["nonlatest_hint"] += int(hint is not None and hint!=indices[-1])
            for c in range(2):
                changed = prior is not None and prior[c]!=truth[c]
                if changed:
                    elapsed[c] = 0
                elif elapsed[c] is not None:
                    elapsed[c] += 1
                if d>0:
                    accounting["transitions"] += 1
                    accounting["stable_transitions"] += int(not changed)
                periods = ["all"]
                if d==0:
                    periods.append("first")
                if d>=2:
                    periods.append("after_day_two")
                if d>=len(days)-7:
                    periods.append("last_seven")
                if changed:
                    periods.append("switch")
                if elapsed[c] is not None and 1<=elapsed[c]<=6:
                    periods.append("after_switch_1_6")
                for part in periods:
                    accounting[part] += 1
                for name in METHODS:
                    choice = predicted[name][c]
                    for part in periods:
                        accurate[name][part] += int(choice==truth[c])
                    if d>0 and choice!=predictions[d-1][name][c]:
                        flips[name] += 1
                        false_flips[name] += int(not changed)
            prior = truth
    methods = {}
    for name in METHODS:
        methods[name] = dict(by={p:rates(accurate[name][p],accounting[p]) for p in PERIODS},
                             prediction_changes=flips[name], changes_during_stability=false_flips[name])
    return dict(actors=actor_count, counts=dict(accounting), methods=methods)


def report():
    rows = list(stream.users("dev"))
    validate_dev(rows)
    groups = sorted(set(tag for _,tag,_ in rows))
    metrics = {g:summary([r for r in rows if r[1]==g]) for g in groups}
    metrics["all"] = summary(rows)
    for m in ("last","hint","cumulative","week"):
        if metrics["D0"]["methods"][m]["by"]["after_day_two"]["accuracy"] != 1:
            raise ValueError("Clean learning control failed")
    proof = {f:sha256((HOME/f).read_text(encoding="utf8").encode()).hexdigest() for f in
             ["PROTOCOL.md","stream.py","dev_check.py","test_external.py"]}
    return dict(version=stream.VERSION, source=proof, cohort="dev", kind="synthetic-passive",
                dev_digest=sha256(encoded(rows)).hexdigest(), metrics=metrics)


def main():
    if sys.argv[1:] not in ([],["--create"]):
        raise ValueError("Only the development preflight is available")
    target = HOME/"dev_receipt.json"
    expected = report()
    raw = encoded(expected)
    if sys.argv[1:] == ["--create"] and not target.exists():
        with target.open("xb") as handle:
            handle.write(raw)
    if target.read_text(encoding="utf8").encode() != raw:
        raise ValueError("Development inputs, implementation, or aggregate changed")
    print("Verified synthetic development stream", expected["dev_digest"])
    print("Development receipt", sha256(raw).hexdigest())
    print("Actors", expected["metrics"]["all"]["actors"],
          "days", expected["metrics"]["all"]["counts"]["days"])


if __name__=="__main__":
    main()
