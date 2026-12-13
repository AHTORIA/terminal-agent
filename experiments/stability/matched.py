"""Development-calibrated controls without target labels.

Fit distinct thresholds to match (a) the number of decided changes and
(b) the number of declared preferences. The deployed rates can differ.
Coverage and edit count are separate, never one optimized joint score.
"""
from __future__ import annotations
from bisect import bisect_left
from hashlib import sha256
import json
from pathlib import Path

CONTROLS=("k0","k_raw0","k_unpooled0","k_withdraw1","k_invert1","k_fast0",
          "r21x_ridge","r21x_project","r21x_fast","G","H","J")
EPS=1e-12


def magnitude(pair,level):
    return tuple(0 if abs(x)<level else 1 if x>0 else -1 for x in pair)


def switches(seq):
    prior=(0,0)
    n=0
    for pair in seq:
        n+=sum(a!=b for a,b in zip(prior,pair,strict=True))
        prior=pair
    return n


def thresholded(series,level):
    if not level>0:
        raise ValueError("Use a strictly positive level to leave ties unresolved")
    old=(0,0)
    out=[]
    for row in series:
        old=tuple(int(x>0.) if abs(x)>=level else a for x,a in zip(row,old,strict=True))
        out.append(old)
    return out


def count_claims(rows,level):
    return sum(abs(x)>=level for series in rows for pair in series for x in pair)


def changes(rows,level):
    return sum(switches(thresholded(series,level)) for series in rows)


def closest(rows,n,measure):
    # Increasing the cutoff deletes events from each triggered sign path.
    # A subsequence cannot have more alternations from the initial default.
    levels=sorted({v for s in rows for p in s for x in p if (v:=abs(x))>EPS}|{2.})
    lo,hi=0,len(levels)-1
    while lo<hi:
        mid=(lo+hi)//2
        if measure(rows,levels[mid])>n:
            lo=mid+1
        else:
            hi=mid
    counts=[(measure(rows,a),a) for a in levels[max(0,lo-1):lo+1]]
    # Equal discrepancy favors fewer exposures. The search may land at a
    # plateau. Preserve the numeric representative actually chosen.
    actual,level=min(counts,key=lambda kv:(abs(kv[0]-n),kv[0]))
    return dict(level=level,count=actual)


def fit(details):
    details=list(details)
    target=sum(switches(d["choices"]["k1"]) for d in details)
    coverage=count_claims([d["strength"]["k1"] for d in details],.5)
    if not target or not coverage:
        raise ValueError("Degenerate development reference")
    out={}
    for key in CONTROLS:
        scores=[d["strength"][key] for d in details]
        out[key]=dict(edit=closest(scores,target,changes),
                      claim=closest(scores,coverage,count_claims))
    return dict(anchor="k1",anchor_cutoff=.5,edits=target,claims=coverage,methods=out)


def apply(plan,detail):
    if tuple(sorted(plan["methods"]))!=tuple(sorted(CONTROLS)):
        raise ValueError("Incomplete controls")
    actions,scores={},{}
    for name,settings in plan["methods"].items():
        signal=detail["strength"][name]
        actions["matched_"+name]=thresholded(signal,settings["edit"]["level"])
        # This series is binary. A positive/negative entry means a declaration,
        # a zero means no declaration. It is not a calibrated confidence.
        scores["matched_"+name]=[magnitude(p,settings["claim"]["level"]) for p in signal]
    return actions,scores


def dev_fit(root):
    folder=root/"dev"
    if not (folder/"means.json").is_file():
        raise ValueError("Need a completed dev run")
    snapshots=[]
    for i in range(48):
        record=json.loads((folder/f"{i:03}.json").read_bytes())
        details=record["details"]
        if not record["summary"]["scene"].startswith("D") or record["summary"]["null"]:
            raise ValueError("Calibration requires development-only snapshots")
        snapshots.append({k:{n:v for n,v in details[k].items() if not n.startswith("matched_")}
                          for k in ("choices","strength")})
    data=json.dumps(snapshots,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    return dict(**fit(snapshots),inputs=sha256(data).hexdigest(),people=len(snapshots))


if __name__=="__main__":
    from argparse import ArgumentParser
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--dev",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    data=dev_fit(args.dev)
    text=(json.dumps(data,sort_keys=True,indent=2)+"\n").encode()
    if args.out.exists():
        if args.out.read_bytes()!=text:
            raise ValueError("Calibration settings changed")
    else:
        with args.out.open("xb") as f:
            f.write(text)
    print(data["edits"],data["claims"],data["inputs"])
    for k,v in data["methods"].items():
        print(k, v["edit"]["count"],v["claim"]["count"])
