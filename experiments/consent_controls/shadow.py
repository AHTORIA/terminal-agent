"""Descriptive dev-only decomposition on the frozen policies, without counterfactual rewards as inputs.

Use the actual observations for all decision shadows. No shadow choice
changes the history. No world import beyond the public dev entry point.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import fmean
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from experiments.consent_world.api import View,run
from experiments.consent_controls import policy,replay

COIN="r24x_coin"


def choices(trajectory,arms):
    """Yield contemporaneous greedy predictions, before appending the real action."""
    history=[]
    policies={key:factory() for key,factory in arms.items()}
    for observed,arrivals in trajectory:
        v=View(observed.day,observed.context,observed.allowed,observed.request,observed.refusal,
               False,observed.remaining,tuple(history),arrivals)
        selected={name:actor(v) for name,actor in policies.items()}
        if any(out.explore or out.p_ask not in v.allowed for out in selected.values()):
            raise ValueError("Expected legal greedy actions")
        yield selected
        history.append(observed)


def summarize(panel,arm):
    """The coin log is a common baseline. The own log holds each policy's generated history."""
    methods=policy.FACTORIES if arm==COIN else {arm:policy.FACTORIES[arm]}
    rows=[]
    for user in panel:
        trajectory=((r.move,r.arrivals) for r in user.days)
        track=choices(trajectory,methods)
        costs={k:[] for k in methods}
        actual=[]
        requested=0
        for item,shadows in zip(user.days,track,strict=True):
            m=item.move
            chosen=shadows[arm]
            if chosen.claim!=m.claim or not m.explore and chosen.p_ask!=m.action:
                raise ValueError("Non-experiment changed")
            if arm==COIN:
                if m.can_randomize:
                    if not m.explore or m.p_ask!=.5:
                        raise ValueError("Missed coin opportunity")
                if not (shadows["r24x_ids"]==shadows["r24x_latent"]==shadows[COIN]):
                    raise ValueError("Latent exploitation changed with exploration rule")
                if shadows["r24x_ids"].claim!=shadows["r24x_request"].claim:
                    raise ValueError("Request was used as durable evidence")
            if len(m.allowed)==1:
                continue
            def loss(q):
                return max(item.u0,item.u1)-((1-q)*item.u0+q*item.u1)
            actual.append(loss(m.p_ask))
            for name,out in shadows.items():
                costs[name].append(loss(out.p_ask))
            requested+=int(m.explore)
        if arm==COIN and requested!=min(24,sum(a.offer for a in user.days)):
            raise ValueError("Coin schedule mismatch")
        rows.append((fmean(actual),{k:fmean(v) for k,v in costs.items()}))
    return dict(actual=fmean(r[0] for r in rows),greedy={k:fmean(r[1][k] for r in rows) for k in methods})


def run_report():
    frozen=json.loads((HERE/"final.json").read_bytes())
    if frozen["inputs"]!=replay.recorded_inputs("final"):
        raise ValueError("Source drift")
    entries=[]
    for i,seed in enumerate(replay.dev.SEEDS):
        data={}
        for arm,factory in policy.FACTORIES.items():
            panel=run("dev",factory,random_seed=seed)
            digest=sha256(json.dumps([[tuple(r.move) for r in user.days] for user in panel],
                            allow_nan=False,separators=(",",":")).encode()).hexdigest()
            expected=frozen["scores"][arm]["trials"][i]
            if expected["seed"]!=seed or digest!=expected["sha_moves"]:
                raise ValueError("Different original decisions")
            data[arm]=summarize(panel,arm)
            if not isclose(data[arm]["actual"],expected["summary"]["free"]["loss"],abs_tol=1.e-12):
                raise ValueError("Loss mismatch")
        entries.append(dict(seed=seed,results=data))
    means={}
    for arm in policy.FACTORIES:
        actual=fmean(e["results"][arm]["actual"] for e in entries)
        own=fmean(e["results"][arm]["greedy"][arm] for e in entries)
        common=fmean(e["results"][COIN]["greedy"][arm] for e in entries)
        means[arm]=dict(actual=actual,own=own,common=common,direct=actual-own,history=own-common)
    if frozen["inputs"]!=replay.recorded_inputs("final"):
        raise ValueError("Source drift")
    return dict(split="dev",people=64,reference=COIN,means=means,trials=entries)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    result=run_report()
    if args.verify:
        if result!=json.loads((HERE/"shadow.json").read_bytes()):
            raise ValueError("Shadow diagnostics differ")
        print("Verified all 24 development panels and their deterministic shadows")
    else:
        print(json.dumps(result,sort_keys=True,allow_nan=False,indent=2))
