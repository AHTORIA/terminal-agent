"""Descriptive dev diagnostic. Two same-family model assessments, no human reference.

Use only the common visible user_a sessions. Never open probe labels, other actors,
candidate prompts, or reader choices. Missing judgements stay in the denominator.
"""
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"procedure_replay"))
import interface as obs
import focused
import mempabench as mp

LABELS=("+","-","?")
ABSENT="missing"


def digest(v):
    raw=json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()
    return sha256(raw).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def pair(a,b,labels):
    counts=Counter(zip(a,b,strict=True))
    n=len(a)
    require(n and set(a+b) <= set(labels),"Incomplete or malformed ratings")
    shared=sum(counts[k,k] for k in labels)
    expected=sum(a.count(k)*b.count(k) for k in labels)
    return dict(n=n,agree=shared,labels=labels,
                kappa=(n*shared-expected)/(n*n-expected) if expected<n*n else None,
                counts=[[counts[l,k] for k in labels] for l in labels])


def load_ratings(path,keys):
    values=read(path)
    require([(i,j) for i,j,*_ in values]==keys,"Ratings do not cover the ordered actions")
    require(all(v in LABELS and s in obs.SCOPE and d in obs.DOMAINS for _,_,v,s,d in values),
            "Bad rating label")
    return [tuple(item[2:]) for item in values]


def stats(raters,pred):
    x,y=raters
    require(len(x)==len(y)==len(pred)>0,"Mismatched opportunities")
    agree=[(a,q) for a,b,q in zip(x,y,pred) if a==b]
    n=len(agree)
    known=sum(a!="?" for a,_ in agree)
    signed=sum(q in ("+","-") for _,q in agree)
    hits=sum(a==q and a!="?" for a,q in agree)
    return dict(n=n,signed_reference=known,signed_prediction=signed,
                hits=hits,exact_including_neutral=sum(a==q for a,q in agree),
                missed=sum(q==ABSENT for _,q in agree),
                confusion={a:dict(Counter(q for l,q in agree if l==a)) for a in LABELS},
                signed_precision=hits/signed if signed else None,
                signed_recall=hits/known if known else None,
                agreement_in_all=[sum(a==q for a,q in zip(person,pred)) for person in raters],
                signed_in_all=sum(q in ("+","-") for q in pred),
                unscored_in_all=pred.count(ABSENT))


def aligned(s,r,verified):
    values=obs.actions(s)
    slots=[ABSENT]*len(values)
    if not values or r.reason=="unparsed":
        return slots
    key=(r.attribute,r.setting)
    if values.count(key)!=1:
        return slots
    # A separate request predicts a setting, not a polarity toward the
    # just observed action. Do not convert it into an acceptance.
    if r.stance=="request":
        return slots
    if r.stance=="unclear":
        slots[values.index(key)]="?"
    elif not verified or r.usable:
        slots[values.index(key)]={"reject":"-","accept":"+"}[r.stance]
    return slots


def compare(root,run):
    meta=read(run/"config.json")
    require(meta["raw"]==mp.REVISION and meta["archive"]==mp.HASHES["user_a"],"Dev only")
    raw,_=mp.load(root,actor="user_a")
    views=tuple(map(obs.compact,raw))
    visible=digest([obs.render(s) for s in views])
    require(visible==meta["visible"],"View or release changed")
    keys=[(i,j) for i,s in enumerate(views) for j in range(len(obs.actions(s)))]
    people=[load_ratings(HERE/f"rater_{k}.json",keys) for k in ("a","b")]
    values=[[list(v[i] for v in person) for person in people] for i in range(3)]
    observer=meta.get("observer","classic")
    records=[]
    signals=[]
    for i,s in enumerate(views):
        row=read(run/"signals"/f"{i:03}.json")
        key,_,_,_=focused.extract_call(s,observer)
        require(digest(key)==row["key"] and row["stage"]=="extract","Wrong observation")
        signals.append(focused.extract_reading(s,row["value"],observer))
        records.append(row["value"])
    require(read(run/"verified.json")["readings"]==[asdict(v) for v in signals],"Signal changed")
    reference=dict(polarity=pair(*values[0],LABELS),scope=pair(*values[1],obs.SCOPE),
                   domain=pair(*values[2],obs.DOMAINS))
    def detail(verified):
        pred=[a for s,r in zip(views,signals) for a in aligned(s,r,verified)]
        return stats(values[0],pred)
    def match(i,m):
        data=[(a[n],m[j]) for a,b in [values[i]] for n,(j,_) in enumerate(keys) if a[n]==b[n]]
        return dict(common=len(data),matches=sum(x==q for x,q in data))
    return dict(setting="public synthetic user_a, two same-family model assessments, not ground truth",
                model=meta["model"],observer=observer,visible=visible,ratings=digest(people),responses=digest(records),
                sessions=len(views),actions=len(keys),reference=reference,
                session_reasons=dict(Counter(x.reason for x in signals)),
                scopes=dict(Counter(x.scope for x in signals)),
                scope=match(1,[s.scope if s.reason!="unparsed" else ABSENT for s in signals]),
                domain=match(2,[s.domain if s.reason!="unparsed" else ABSENT for s in signals]),
                eligible_outside_marked_sessions=sum(r.usable and not obs.actions(s)
                                                     for r,s in zip(signals,views)),
                raw_action_polarity=detail(False),usable_action_polarity=detail(True))


def main():
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--run",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    answer=compare(args.root,args.run)
    body=(json.dumps(answer,sort_keys=True,indent=2)+"\n").encode()
    if args.out.exists():
        require(args.out.read_bytes()==body,"Refuse to replace an existing report")
    else:
        args.out.parent.mkdir(exist_ok=True,parents=True)
        with args.out.open("xb") as f:
            f.write(body)
    print(answer["observer"],answer["reference"]["polarity"],answer["usable_action_polarity"])


if __name__=="__main__":
    main()
