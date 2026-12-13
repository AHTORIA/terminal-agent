"""Re-evaluate predeclared R10 and R27 decisions from released numeric summaries."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]/"results"
T0 = "T0_no_evidence"


def read(name):
    return json.loads((ROOT/name).read_bytes())


def data_hash(data):
    return sha256(json.dumps(data, ensure_ascii=False, allow_nan=False,
                            separators=(",",":"),sort_keys=True).encode()).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def nli(model):
    d = read(f"r10-{model}-holdout/summary.json")
    frozen = read(f"r10-{model}-dev/calibration.json")
    require(d["model"]==model and d["split"]=="holdout" and d["n"]==18000 and
            frozen["lock"]==d["lock"] and data_hash(frozen)==d["calibration"],"R10 lock")
    orig = d["original"]
    require(d["stress"]["crossed_sets"]==234 and not d["stress"]["missing"],"R10 crossings")
    rows = orig["all"]
    contrasts = {}
    stable = orig["condition-"+T0]["methods"]
    for k in ("neutral","mean"):
        c = rows["robust_minus"][k]
        diff = rows["methods"]["robust"]["correct"]-rows["methods"][k]["correct"]
        loss = stable[k]["correct"]-stable["robust"]["correct"]
        require(c["blocks"]==8 and abs(diff/18000-c["delta"])<1e-12 and
                stable[k]["n"]==stable["robust"]["n"]==3600,"R10 counts")
        contrasts[k] = dict(diff=diff, ci=c["ci95"], retain_loss=loss,
                            pass_all=diff>=360 and c["ci95"][0]>0 and loss<=72)
    return dict(contrasts=contrasts, supported=all(c["pass_all"] for c in contrasts.values()))


def one(d, key, method):
    row = d[key]["all"]
    require(row["n"]==(234 if key=="strict" else 18000),"R27 denominator")
    groups = [v for k,v in d[key].items() if k.startswith("a/")]
    require(len(groups)==8 and sum(v["n"] for v in groups)==row["n"] and
            sum(v["correct"][method] for v in groups)==row["correct"][method],"Attribute coverage")
    return row["correct"][method]


def verdict():
    main = read("r27-holdout/summary.json")
    extra = read("r27-holdout/maps/summary.json")
    require(main["split"]==extra["split"]=="holdout","Unreleased data")
    require(data_hash(read("r27-dev/frozen.json"))==main["calibration"] and
            data_hash(read("r27-dev/maps/calibration.json"))==extra["model"],"Wrong fitting phase")
    require(set(main["models"])=={"bge","e5","mini","rerank"},"Model set")
    stage = {}
    for m,d in main["models"].items():
        diff = [one(d,k,"product")-one(d,k,"maxrel") for k in ("original","strict")]
        stage[m] = dict(diff=diff,passed=diff[0]>=0 and diff[1]>0)
    stats = {}
    for m in ("paired_direct","orig_split","orig_flip","orig_direct"):
        row = {}
        for sub in ("original","strict"):
            gap = one(extra,sub,"paired_split")-one(extra,sub,m)
            c = extra[sub]["contrasts"][m]
            require(c["blocks"]==8 and c["draws"]==10000 and c["seed"]==20261213 and
                    abs(gap/extra[sub]["all"]["n"]-c["delta"])<1e-12,"Invalid difference")
            row[sub]=dict(gap=gap,ci=c["ci95"],macro=c["block_delta"],sign=c["block_sign"])
        stats[m]=row

    def better(method, points):
        r=stats[method]["strict"]
        return 100*r["gap"]>=234*points and r["ci"][0]>0

    b1=better("paired_direct",5)
    b2=better("orig_split",3)
    retain=extra["original"][T0]
    require(retain["n"]==3600,"T0 count")
    b3=b1 and retain["correct"]["paired_split"]>=3420 and min(
        stats[k]["original"]["gap"] for k in ("paired_direct","orig_split"))>=-360
    b4=stats["orig_flip"]["original"]["gap"]<0 and stats["orig_flip"]["strict"]["gap"]>0
    return dict(nli={m:nli(m) for m in ("mini","deberta")},product=stage,
                product_supported=all(d["passed"] for d in stage.values()),
                paired=stats,criteria=dict(B1=b1,B2=b2,B3=b3,B4=b4))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    data=verdict()
    body=(json.dumps(data,sort_keys=True,indent=2)+"\n").encode()
    if args.out:
        with args.out.open("xb") as file:
            file.write(body)
    else:
        require(json.loads(body)==read("r27-holdout/verdict.json"),"Archive has changed")
    print({k:v["supported"] for k,v in data["nli"].items()},data["product_supported"],data["criteria"])
