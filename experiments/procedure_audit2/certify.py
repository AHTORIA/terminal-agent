"""Check fixed public user_a exports. No archive access or scoring invocation."""
from __future__ import annotations

from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from audit import DEV, METRICS, ORDERS, check, dev, read


def fingerprint():
    return {p.name:sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for p in sorted(HERE.glob("*.py"))}


def versions():
    """V3 contains one physical run; the second publication only changed the scorer."""
    def report(key):
        path = HERE.parents[1] / "results/r14p" / f"r14p-user_a-q4-{key}.json"
        return read(path,DEV[key],lf=True)
    old = report("v3-all")
    current = report("v3-paired")
    stripped = deepcopy(current)
    for row in stripped["algorithms"].values():
        check(set(row.pop("both_orders")) == set(METRICS), "Missing exact intersections")
    old_id, new_id = old.pop("scorer_sha256"), stripped.pop("scorer_sha256")
    check(old_id != new_id and old == stripped, "Something besides the joint counts and scorer changed")
    return {"previous":old_id, "paired":new_id}


def point(arm,k):
    lo,hi = arm["robust"][k]
    check(lo == hi, "Expected exact joint results")
    return lo


def diagnose(source, exact=None):
    arms = source["arms"]
    metrics = {}
    for k in METRICS:
        metrics[k] = {}
        for field in ("unlinked","aggregate_only"):
            pairs = [row[field][k] for row in arms.values()]
            metrics[k][field] = dict(point=sum(lo == hi for lo,hi in pairs),
                sum_width=sum(hi-lo for lo,hi in pairs),max_width=max(hi-lo for lo,hi in pairs))
        if exact is not None:
            ok = 0
            for name,row in arms.items():
                paired = exact["arms"][name]
                value = point(paired,k)
                lo,hi = row["aggregate_only"][k]
                check(row["aggregate_only"] == paired["aggregate_only"],
                      "Reported joint scores affected the aggregate estimate")
                check(paired["joint_from_scorer"] and not row["joint_from_scorer"] and lo <= value <= hi,
                      "Direct scoring outside the certified outer interval")
                ok += 1
            metrics[k]["direct_inside"] = ok
    rows = {}
    for name,row in arms.items():
        orders = [row["orders"][o] for o in ORDERS]
        counts = {k:[x["hits"][k] for x in orders] for k in METRICS}
        counts.update({k:[x[k] for x in orders] for k in ("change_post_hits","other_final_hits",
                       "e3_hits","e4_hits","invalid_final","invalid_pre")})
        result = dict(orders=counts,denominators=orders[0]["denominators"],
                      transitions=[x["pet_cells"] for x in orders],context_pairs=[x["cs_pairs"] for x in orders],
                      unlinked=row["unlinked"],aggregate=row["aggregate_only"],
                      direct={k:point(exact["arms"][name],k) for k in METRICS} if exact else None,
                      order_changes={k:row["sensitivity"][k]["changed"] for k in ("psa","pre")},
                      logical=row["cost"]["logical"],edits=[row["cost"]["editor_windows"],
                      row["cost"]["editor_failures"],row["cost"]["editor_changes"]])
        rows[name] = result
    comparisons = dict(pairs=0,opposite_strict=0,one_tie=0,two_ties=0,consistent_strict=0,
                       separated_aggregate=0)
    for a,b in combinations(rows.values(),2):
        comparisons["pairs"] += 1
        x,y = [i-j for i,j in zip(a["orders"]["psa"],b["orders"]["psa"],strict=True)]
        label = ("opposite_strict" if x*y<0 else "consistent_strict" if x*y>0 else
                 "one_tie" if x or y else "two_ties")
        comparisons[label] += 1
        ai,aj = a["aggregate"]["psa"]
        bi,bj = b["aggregate"]["psa"]
        comparisons["separated_aggregate"] += int(aj < bi or bj < ai)
    logical, physical = source["logical"],source["physical"]
    return dict(arm_count=len(arms),inputs="one public synthetic development person",logical=logical,
                physical=physical,profile=source["profile"],seed=source["seed"],orders=list(ORDERS),
                metric_summary=metrics,pairwise_psa=comparisons,conditions=rows)


def build():
    files = fingerprint()
    ids = versions()
    jobs = {k:dev(k)["user_a"] for k in DEV}
    result = {}
    for k in ("all","v2-D","v3-all"):
        result[k] = diagnose(jobs[k],jobs["v3-paired"] if k=="v3-all" else None)
    check(files == fingerprint(), "Audit source changed")
    return dict(public_actor="user_a", snapshots_lf_sha256=DEV, audit_lf_sha256=files,
                paired_validation=ids, releases=result)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,help="New file, otherwise verify review.json")
    args = cli.parse_args()
    result = build()
    payload = (json.dumps(result,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()
    if args.out:
        with args.out.open("xb") as handle:
            handle.write(payload)
    else:
        check(payload == (HERE/"review.json").read_bytes().replace(b"\r\n",b"\n"),
              "Recalculation differs from the frozen development report")
    print("Aggregate only, no further model calls. LF SHA-256",sha256(payload).hexdigest())
    for name,v in result["releases"].items():
        points = {k:f"{x['unlinked']['point']}->{x['aggregate_only']['point']}"
                  for k,x in v["metric_summary"].items()}
        print(name,v["arm_count"],"conditions",points,
              sum(x.get("direct_inside",0) for x in v["metric_summary"].values()),"direct counts checked")


if __name__ == "__main__":
    main()
