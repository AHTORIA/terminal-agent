"""Common prequential panel. Scoring runs after every method consumes the same observation list."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

HERE=Path(__file__).resolve().parent
EXP=HERE.parent
sys.path[:0]=[str(EXP),str(EXP/"order")]
from stability.policy import measure, RISK
from stability import matched
from stability_compare import policy as compare
from order import methods
from players import direct


def digest(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def series(observed,period=None):
    out,window=[],[]
    for moves,cues in observed:
        w=window[-period:] if period else window
        totals=[sum(row[c] for row in w) for c in (0,1)]
        out.append(tuple(int(a>1e-12) for a in totals))
        z=[0.,0.]
        for sign,indices,_ in cues:
            for i in indices:
                c,a=moves[i]
                z[c]+=(2*a-1)*(1 if sign else -1)/len(indices)
        window.append(z)
    return out


def count_all(guess,margin,truth,null):
    counts=Counter(n=len(truth)*2)
    if margin is not None:
        counts["scored"]=1
    for c in (0,1):
        streak=0
        switched=None
        previous_claim=None
        for t,y in enumerate(truth):
            pred=guess[t][c]
            old=guess[t-1][c] if t else 0
            if type(pred) is not int or pred not in (0,1):
                raise ValueError("Invalid binary decision")
            changed=int(old!=pred)
            counts["edits"]+=changed
            if not null:
                correct=int(pred==y[c])
                counts["hits"]+=correct
                counts["benefit"]+=changed*correct
                counts["harm"]+=changed*(1-correct)
                if t:
                    same=y[c]==truth[t-1][c]
                    if not same:
                        switched=t
                    counts["steady"]+=int(same)
                    counts["steady_edits"]+=int(same)*changed
                if switched is not None and t-switched<7:
                    counts["d7"]+=1
                    counts["d7_hits"]+=correct
                if t>=14 and all(v[c]==y[c] for v in truth[t-14:t]):
                    counts["retain"]+=1
                    counts["retain_hits"]+=correct*int(guess[t-14][c]==y[c])
            if margin is not None:
                strength=margin[t][c]
                if not -1.00000001<=strength<=1.00000001:
                    raise ValueError("Expected bounded signed score")
                if abs(strength)>=.5:
                    label=int(strength>0)
                    counts["claims"]+=1
                    counts["ever"]=1
                    if not null:
                        counts["wrong"]+=int(label!=y[c])
                    streak=streak+1 if previous_claim==label else 1
                    previous_claim=label
                    if streak>=7:
                        counts["persist"]=1
                else:
                    streak=0
                    previous_claim=None
                if abs(strength)>1e-12:
                    counts["resolved"]+=1
                    if not null:
                        counts["resolved_wrong"]+=int((strength>0)!=y[c])
    return dict(counts)


def timing(fn,observed,costs,name):
    start=perf_counter()
    out=fn(observed)
    costs[name]=round(perf_counter()-start,7)
    return out


def forecast(observed):
    costs={}
    decisions,confidence,wealth,utilities=timing(lambda logs:measure(logs,include_decision_scores=True),
                                               observed,costs,"interval_family")
    nearby,strength=timing(compare.measure,observed,costs,"independent_family")
    prior,scores,diag=timing(methods.measure,observed,costs,"ghj_family")
    simple=timing(direct,observed,costs,"simple_family")
    controls={k:prior[k] for k in ("G","H","mix","J","pair")}
    confidence.update(strength)
    confidence.update({k:scores[k] for k in controls})
    for source in (nearby,controls,simple,{"all":series(observed),"last7":series(observed,7)}):
        if set(decisions)&set(source):
            raise ValueError("Ambiguous label")
        decisions.update(source)
    return decisions,confidence,wealth,diag,costs,utilities


def assess(actor,scene,days, *, plan=None):
    observed=tuple((m,z) for m,z,_ in days)
    truth=tuple(s for _,_,s in days)
    null=all(y==(None,None) for y in truth)
    if not truth or not (null or all(all(type(x) is int and x in (0,1) for x in y) for y in truth)):
        raise ValueError("Expected all or no outcomes per person")
    before=digest(observed)
    decisions,confidence,ledger,diag,costs,utilities=forecast(observed)
    if before!=digest(observed):
        raise ValueError("Observations mutated")
    if plan:
        a,s=matched.apply(plan,dict(strength=confidence))
        decisions.update(a)
        confidence.update(s)
    records={}
    for method,guess in decisions.items():
        strength=confidence.get(method)
        if len(guess)!=len(days) or strength is not None and len(strength)!=len(days):
            raise ValueError("Incorrect prediction horizon")
        records[method]=count_all(guess,strength,truth,null)
    for method in ledger[0]:
        peak=max(max(max(pair) for pair in log[method]) for log in ledger)
        records[method]["test_peak"]=round(peak,9)
        records[method]["test_ever"]=int(peak>=RISK)
    # H/J use their old global null statistic and threshold (20), not four
    # separate directional tests. Report separately.
    for k,n in (("H","h_peak"),("J","j_peak")):
        records[k]["old_peak"]=diag[n]
    run=dict(choices=decisions,strength=confidence,actions=utilities,wealth=ledger,prior=diag)
    summary=dict(actor=actor,scene=scene,null=null,day_count=len(days),visible=before,
                 truth=digest(truth),history=digest(run),methods=records)
    return summary,run,costs


def metrics(row,name):
    s=Counter(row["methods"][name])
    null=row["null"]
    m=dict(change=s["edits"]/s["n"])
    if not null:
        m.update(accuracy=s["hits"]/s["n"],harm=s["harm"]/s["n"],benefit=s["benefit"]/s["n"],
                 precision=s["benefit"]/s["edits"] if s["edits"] else None,
                 recovery=s["d7_hits"]/s["d7"] if s["d7"] else None,
                 retain=s["retain_hits"]/s["retain"] if s["retain"] else None,
                 steady_change=s["steady_edits"]/s["steady"] if s["steady"] else None)
    if "test_ever" in s:
        m["cross"]=s["test_ever"]
    if "scored" in s:
        m.update(coverage=s["claims"]/s["n"],ever=s["ever"],persistent=s["persist"],
                 resolved=s["resolved"]/s["n"])
        if not null:
            m.update(wrong=s["wrong"]/s["n"],resolved_wrong=s["resolved_wrong"]/s["n"])
    return m


def summarize(rows):
    from statistics import fmean
    if len({r["actor"] for r in rows})!=len(rows) or len({r["null"] for r in rows})!=1:
        raise ValueError("Expected unique persons with common outcome availability")
    result={}
    for method in rows[0]["methods"]:
        per=[metrics(r,method) for r in rows]
        table={}
        for label in per[0]:
            sample=[x[label] for x in per if x[label] is not None]
            table[label]=dict(people=len(sample),mean=round(fmean(sample),9) if sample else None)
        result[method]=table
    return result


def store(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    body=(json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()
    if path.exists():
        if path.read_bytes()!=body:
            raise ValueError("Refuse to replace "+str(path))
        return
    with path.open("xb") as f:
        f.write(body)


def run(dataset,folder, *, plan=None):
    if folder.resolve().is_relative_to(EXP.parent):
        raise ValueError("Keep detailed trajectories outside checkout")
    rows=[]
    start=perf_counter()
    costs=Counter()
    for i,entry in enumerate(dataset):
        row,details,t=assess(*entry,plan=plan)
        store(folder/f"{i:03}.json",dict(summary=row,details=details))
        rows.append(row)
        costs.update(t)
        if (i+1)%8==0:
            print("finished",i+1,round(perf_counter()-start,2),flush=True)
    summary=summarize(rows)
    store(folder/"counts.json",rows)
    store(folder/"means.json",summary)
    print("aggregate",digest(summary),"timing",dict(costs),flush=True)
    return rows,summary
