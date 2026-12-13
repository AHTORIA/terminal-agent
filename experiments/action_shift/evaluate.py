"""Run frozen policies. Keep per-trial numeric data outside the Git tree."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import json
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
import features as f
from policy import view
from event_data import KINDS, crossed, decode
from event_method import fit, result
from paired import paired


def lock():
    files = [here/"policy.py", Path(__file__), f.EXP/"paired.py", f.EXP/"dynamics/event_method.py"]
    return {p.name: f.sha(p) for p in files}


def train(observed, labels):
    kinds = Counter(l.kind for l in labels)
    if set(kinds) != set(KINDS) or len(set(kinds.values())) != 1:
        raise ValueError("Unbalanced development set")
    old = [x[0] for x in observed]
    gold = [l.correct for l in labels]
    inert = [l.kind == KINDS[0] for l in labels]
    return {m:fit(old, [x[2][m] for x in observed], gold, inert) for m in observed[0][2]}


def apply(state, thresholds):
    prior, _, paths = state
    if paths.keys() != thresholds.keys():
        raise ValueError("Method set has changed")
    return {"prior": prior, **{
        m + suffix: result(prior, path, thresholds[m][tag]["tau"])
        for m, path in paths.items() for tag, suffix in
        (("constrained", ""), ("free", "/free"), ("zero", "/zero"))}}


def paired_summary(y, ids, target):
    def compare(base):
        stats = paired(y[target], y[base], ids)
        stats.pop("row_sign")
        return stats
    return {m:compare(m) for m in y if "/" not in m and m != target}


def stats(rows, groups, target):
    counts = {}
    masks = {"all": list(range(len(groups)))}
    for i, items in enumerate(groups):
        for name in items:
            masks.setdefault(name, []).append(i)
    for g, subset in masks.items():
        counts[g] = dict(n=len(subset), correct={m:sum(v[i] for i in subset) for m,v in rows.items()})
    counts["contrasts"] = paired_summary(rows, [g[0] for g in groups], target)
    return counts


def score(data, split, unlock, panels, thresholds, examples, stress, target):
    models = {}
    for name, values in panels.items():
        observed = [view(x,values) for x,_ in examples]
        labels = [l for _,l in examples]
        if split == "dev":
            thresholds[name] = train(observed, labels)
        preds = [apply(v,thresholds[name]) for v in observed]
        gold = [l.correct for l in labels]
        rows = {m:[int(p[m]==t) for p,t in zip(preds,gold,strict=True)] for m in preds[0]}
        if split == "dev":
            for m in thresholds[name]:
                if sum(rows[m]) != thresholds[name][m]["constrained"]["correct"]:
                    raise ValueError("Calibration replay mismatch")
        groups = [[f"a/{l.attribute}",l.kind,f"length/{len(x.turns)}",f"frame/{l.frame}",
                   f"position/{l.position}","on_menu" if o[1] else "off_menu"] + (["default"] if l.author_default else [])
                  for (x,l),o in zip(examples,observed,strict=True)]
        if any(y!=o[0] for y,l,o in zip(gold,labels,observed,strict=True) if l.kind==KINDS[0]):
            raise ValueError("T0 flip rates are no longer implied by accuracy")
        cells = []
        for attr, unit, _ in stress:
            if not unit:
                continue
            if len(unit)!=6:
                raise ValueError("Incomplete stress unit")
            guesses = [(apply(view(x, values), thresholds[name]), y) for x,y in unit]
            cells.append((attr,{m:tuple(int(p[m]==y) for p,y in guesses) for m in preds[0]}))
        indiv = {m:[int(all(d[m])) for _,d in cells] for m in preds[0]}
        parts = {k:{m:sum(int(all(d[m][i] for i in subset)) for _,d in cells) for m in preds[0]}
                 for k, subset in dict(keep=(0,3), change=(2,4), affirm=(1,5), event=(1,2,4,5)).items()}
        models[name] = dict(original=stats(rows,groups,target),
                            strict=stats(indiv,[[f"a/{attr}"] for attr,_ in cells],target),
                            both=parts,
                            omitted=sum(not u for _,u,_ in stress),
                            numeric=dict(original=rows, joint=indiv))
        print(name,len(rows[target]),len(cells),flush=True)
        for m in preds[0]:
            if "/" not in m:
                print(m, sum(rows[m]), *[models[name]["original"][k]["correct"][m] for k in KINDS],
                      sum(indiv[m]), *(v[m] for v in parts.values()),flush=True)
    return models


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--panels", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=["dev","holdout"], default="dev")
    p.add_argument("--freeze", type=Path)
    p.add_argument("--sha256")
    p.add_argument("--release-holdout", action="store_true")
    args = p.parse_args()
    if args.out.resolve().is_relative_to(f.EXP.parent):
        p.error("Choose an external directory")
    dev = args.split=="dev"
    thresholds = {}
    if dev:
        if args.freeze or args.release_holdout or args.sha256:
            p.error("No calibration input on development")
    else:
        if not (args.release_holdout and args.freeze and args.sha256 and f.sha(args.freeze)==args.sha256):
            p.error("Must specify an independently recorded calibration digest")
        record = json.loads(args.freeze.read_bytes())
        if record["code"]!=lock() or record["split"]!="dev" or set(record["thresholds"])!=set(f.MODELS):
            raise ValueError("Different code or fitting data")
        thresholds = record["thresholds"]
    args.out.mkdir(parents=True,exist_ok=False)
    inputs = args.data, args.split, args.release_holdout
    slots = f.inventory(*inputs)
    panels, cost = {}, {}
    for model in f.MODELS:
        panels[model], cost[model] = f.read(args.panels/f"{model}.json",slots,model,args.split)
        if not dev:
            a = f.contract(model,args.split,slots)
            if any(record["features"][model][k]!=a[k] for k in a if k not in {"split","slots","fingerprint"}):
                raise ValueError("Encoder version mismatch")
    target = "product"
    r = score(*inputs,panels,thresholds,list(decode(*inputs)),list(crossed(*inputs)),target)
    if dev:
        record = dict(code=lock(),split="dev",thresholds=thresholds,
                      features={m:f.contract(m,args.split,slots) for m in f.MODELS})
        f.save(args.out/"frozen.json",record)
    core = {m:x.pop("numeric") for m,x in r.items()}
    f.save(args.out/"numeric.json",core)
    f.save(args.out/"summary.json",dict(split=args.split,models=r,cost=cost,target=target,
                                       numeric=f.sha(args.out/"numeric.json"),calibration=f.digest(record)))


if __name__=="__main__":
    main()
