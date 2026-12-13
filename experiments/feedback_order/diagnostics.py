"""R19X aggregate reporting. One cohort at a time, with an explicit no-label path."""
from collections import Counter
from math import isfinite

THRESHOLDS = (2,3)
WINDOWS = ("all","first","last7","switch","recovery_1_7")


def direction(x,t):
    return int(x>=t)-int(x<=-t)


def _rate(k,n):
    return dict(n=n,count=k,rate=round(k/n,8) if n else None)


def summarize(sequence, *, null):
    """Each entry is (days, (predictions, signed strengths, information)). No IDs or raw exports."""
    if not sequence:
        raise ValueError("Empty cohort")
    names = sorted(sequence[0][1][0])
    if not names:
        raise ValueError("Missing forecasts")
    total = Counter()
    method = {key:Counter() for key in names}
    for days,outputs in sequence:
        if any(set(batch)!=set(names) or any(len(x)!=len(days) for x in batch.values()) for batch in outputs):
            raise ValueError("Incomplete measurements")
        pred,z,info = outputs
        total["actors"] += 1
        last_switch = [-100,-100]
        seen = set()
        for d,(moves,cues,truth) in enumerate(days):
            if (null and truth!=(None,None)) or (not null and (len(truth)!=2 or any(
                    type(v) is not int or v not in (0,1) for v in truth))):
                raise ValueError("Mixed or incorrect outcome mode")
            total["days"] += 1
            total["moves"] += len(moves)
            total["cues"] += len(cues)
            total["ambiguous"] += sum(len(ids)>1 for _,ids,_ in cues)
            total["silent"] += int(not cues)
            for c in (0,1):
                total["positions"] += 1
                total["steps"] += int(d>0)
                total["both_actions"] += int((c,0) in moves and (c,1) in moves)
                windows = []
                if not null:
                    changed = d>0 and truth[c]!=days[d-1][2][c]
                    if changed:
                        last_switch[c] = d
                    windows = ["all"]
                    if d==0:
                        windows.append("first")
                    if d>=len(days)-7:
                        windows.append("last7")
                    if changed:
                        windows.append("switch")
                    if 1<=d-last_switch[c]<=7:
                        windows.append("recovery_1_7")
                    total["stable_steps"] += int(d>0 and not changed)
                    total.update(windows)
                for key in names:
                    counter = method[key]
                    selection = pred[key][d][c]
                    strength = z[key][d][c]
                    residual = info[key][d][c]
                    if (type(selection) is not int or selection not in (0,1) or
                            not isfinite(strength) or not isfinite(residual) or residual<0):
                        raise ValueError("Invalid prediction or evidence")
                    if not null and selection==truth[c]:
                        counter.update(windows)
                    if d and selection!=pred[key][d-1][c]:
                        counter["changes"] += 1
                        if not null:
                            counter["stable_changes"] += int(not changed)
                    counter["unsupported"] += int(residual==0)
                    counter["signal_without_info"] += int(residual==0 and strength!=0)
                    counter["sum_info"] += residual
                    counter["sum_abs"] += abs(strength)
                    for t in THRESHOLDS:
                        current = direction(strength,t)
                        if current:
                            counter[t,"active"] += 1
                            counter[t,"positive" if current>0 else "negative"] += 1
                            seen.add((key,t))
                        if d:
                            old = direction(z[key][d-1][c],t)
                            counter[t,"enter"] += int(not old and current!=0)
                            counter[t,"exit"] += int(old!=0 and not current)
                            counter[t,"opposite"] += int(old*current<0)
        for key,t in seen:
            method[key][t,"ever"] += 1
    n = total["positions"]
    out = {}
    for key,h in method.items():
        values = dict(changes=_rate(h["changes"],total["steps"]),
                      unsupported=_rate(h["unsupported"],n),
                      signal_without_info=h["signal_without_info"],
                      mean_information=round(h["sum_info"]/n,8),mean_abs_strength=round(h["sum_abs"]/n,8))
        if not null:
            values.update(accuracy={w:_rate(h[w],total[w]) for w in WINDOWS},
                          stable_changes=_rate(h["stable_changes"],total["stable_steps"]))
        values["thresholds"] = {
            str(t):dict(occupancy=_rate(h[t,"active"],n),positive=h[t,"positive"],negative=h[t,"negative"],
                        ever_person=_rate(h[t,"ever"],total["actors"]),entries=h[t,"enter"],
                        exits=h[t,"exit"],flips=h[t,"opposite"]) for t in THRESHOLDS}
        out[key] = values
    return dict(kind="null_no_accuracy" if null else "prequential",counts=dict(total),methods=out)
