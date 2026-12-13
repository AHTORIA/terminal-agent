"""Recount completed local experiments. Export only controlled fields and hashes."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pilot_live import PILOT, digest, pilot, public, trajectories, write_once
from native import file_sha, fingerprint

HASH = re.compile("[a-f0-9]{64}")
FIELDS = ("pilot","server","server_config","program","inputs","graph","model","harness")
STOPS = {"stop","length","tool_calls","None","content_filter"}
ERRORS = {"OpenAIInvalidRequestError","IndexError","ValueError","ValidationError","LengthFinishReasonError",
          "BadRequestError","KeyError","TypeError","OutputParserException","RuntimeError","AttributeError"}


def audit(path):
    config=json.loads((path/"config.json").read_bytes())
    if any(path.glob("*.pending")) or any(path.glob("*.writing")) or any(path.glob("*.interrupted")):
        raise ValueError("Unresolved transport")
    if not all(HASH.fullmatch(config[k]) for k in FIELDS):
        raise ValueError("Invalid fingerprint")
    ident={k:config[k] for k in FIELDS}
    ident.update(fingerprint(),kind="real_model_synthetic_implementation_probe",source_commit=PILOT)
    for key in ("seed","ctx","temp","output"):
        if type(config[key]) not in (int,float):
            raise ValueError("Incorrect numeric config")
        ident[key]=config[key]
    if ident!=config or file_sha(pilot.__file__)!=ident["pilot"]:
        raise ValueError("Unknown pilot version")
    if digest([pilot.BASE, pilot.ARMS, list(trajectories()), pilot.PROBES])!=ident["inputs"]:
        raise ValueError("Different inputs")
    results=[]
    policies={}
    for scenario,_ in trajectories():
        for arm in pilot.ARMS:
            r=json.loads((path/f"{scenario}-{arm}.json").read_bytes())
            if (r["arm"],r["scenario"])!=(arm,scenario):
                raise ValueError("Invalid arm")
            fault=r["error"]
            if fault:
                if (fault["type"] not in ERRORS or fault["stage"] not in ("optimize","probe-0","probe-1","probe-2")
                        or not set(fault)<={"type","stage","empty"} or type(fault.get("empty",False)) is not bool):
                    raise ValueError("New error class. Review before release.")
            elif len(r["probes"])!=3:
                raise ValueError("Incomplete run")
            if any(type(bit) is not bool for bit in r["changes"]) or type(r["ms"]) not in (float,int):
                raise ValueError("Bad numeric receipt")
            if "policy" in r:
                if digest(r["policy"])!=r["policy_hash"] or len(r["policy"])!=r["chars"]:
                    raise ValueError("Policy digest mismatch")
                policies[scenario,arm]=r["policy_hash"]
            stages=Counter()
            for call in r["http"]:
                if str(call.get("stop")) not in STOPS or call["stage"] not in ("optimize","probe-0","probe-1","probe-2"):
                    raise ValueError("Unknown finish reason or stage")
                for k in ("update_bit","produced_text"):
                    if k in call and type(call[k]) is not bool:
                        raise ValueError("Invalid update category")
                stages[call["stage"]]+=1
            out=public(r)
            for i,probe in enumerate(out["probes"]):
                if (any(type(probe[k]) is not bool for k in ("guide_used","delivered")) or
                    any(type(probe[k]) is not int for k in ("drafts","rejected")) or
                    not stages[f"probe-{i}"] or not 0<=probe["rejected"]<=probe["drafts"]<=3):
                    raise ValueError("Bad probe")
                if probe["delivered"]!=bool((r["probes"][i].get("reply") or "").strip()):
                    raise ValueError("Inconsistent delivery")
            results.append(out)
    total=sum(r["complete_probes"] for r in results)
    expected=dict(config=ident,declared_probes=30,completed=total,arms=results)
    if digest(expected)!=digest(json.loads((path/"summary.json").read_bytes())):
        raise ValueError("Counters or output categories changed")
    summary={}
    for k in ("optimizer","chat"):
        summary[k]={metric:sum(r[k][metric] for r in results)
                    for metric in ("attempts","http_200","tokens_metered","prompt","output")}
    summary["same_text_across_scenarios"]={a:policies["temporary",a]==policies["shift",a] for a in pilot.ARMS
                                         if all((s,a) in policies for s in ("temporary","shift"))}
    summary["probes"]=[]
    for i in range(3):
        observed=[r["probes"][i] for r in results if len(r["probes"])>i]
        summary["probes"].append(dict(assigned=10,completed=len(observed),
            delivered=sum(d["delivered"] for d in observed),guide=sum(d["guide_used"] for d in observed)))
    return dict(**expected,recount=summary)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    report=audit(args.run)
    write_once(args.out,report)
    print(report["recount"])
