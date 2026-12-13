"""Frozen R17 paired replay with person-blocked uncertainty and denominators."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict
import json
import math
from pathlib import Path
import platform
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from predict import predict
from players import ROOT
from evaluate import aggregate, contrast, counts, digest, eligible, save, sha
import world

BIASED = HERE.parent/"feedback_bias"
IND = HERE.parent/"feedback_external"

SPLITS = ("dev", "external", "validation", "bias-dev", "test", "ood", "bias-ood")


def population(name):
    if name.startswith("bias"):
        from feedback_bias.stream import users
        return users(name.split("-")[1])
    if name in ("ood","external"):
        from feedback_external.stream import users
        return users("ood" if name == "ood" else "dev")
    return world.users(name)


def sources():
    import evaluate
    files = [ROOT/"examples/emotional-companion/core/relative.py", BIASED/"stream.py",
             BIASED/"comparator.py", *sorted(HERE.glob("*.py"))]
    return {**evaluate.sources(), **{p.relative_to(ROOT).as_posix():sha(p) for p in files}}


def summary(rows):
    return {key:aggregate(r) for key,r in rows.items()}


def tests(all_rows, target):
    pairs = [("H","G"), ("H","centered"), ("mix","G"), ("mix","H"),
             ("H","H_independent"), ("mix","mix_independent"), ("H","H_hint"),
             ("mix","G_separate"), ("mix","soft_vote"), ("mix",target), ("H",target)]
    return {a+"-"+b:contrast(all_rows[a],all_rows[b]) for a,b in pairs}


def run(name, out, fixed):
    grouped = defaultdict(lambda:defaultdict(list))
    all_rows = defaultdict(list)
    actors, totals, durations = set(), [], []
    for i, (pid,group,days) in enumerate(population(name)):
        if pid in actors:
            raise ValueError("Duplicate actor")
        actors.add(pid)
        observed = tuple((m,c) for m,c,_ in days)
        start = time.perf_counter()
        choices, notes = predict(observed)
        durations.append(time.perf_counter() - start)
        save(out/"predictions"/f"{i:04}.json", dict(visible_sha=digest(observed), pid=pid,
             choices={k:"".join(str(2*x+y) for x,y in v) for k,v in choices.items()}))
        mask = eligible(days)
        rows = {k:counts(mask,v) for k,v in choices.items()}
        # Counts and aggregate statistics remain external to the policy.
        info = dict(pid=pid, group=group, trajectory=digest(days), scores=rows,
                    exposure=dict(days=len(days), joint=sum(
                        len({y for y,src,_ in cues if src})>1 for _,cues in observed)),
                    weights=[round(w,8) for w in notes["lambda"]],
                    maximum=round(notes["maximum_log_e"],8), last=round(notes["log_e"],8))
        totals.append(info)
        save(out/"scored"/f"{i:04}.json", info)
        for key, row in rows.items():
            all_rows[key].append(row)
            grouped[group][key].append(row)
        if (i+1)%25 == 0:
            print(i+1,round(sum(durations),3),flush=True)
    if not actors or any(len(g)!=len(actors) for g in all_rows.values()):
        raise ValueError("Unpaired comparison")
    scores = summary(all_rows)
    chooser = fixed or max((k for k in scores if k.startswith("r17x_")),
                           key=lambda k:(scores[k]["match"], k))
    details = dict(days=sum(p["exposure"]["days"] for p in totals),
                   mixed=sum(p["exposure"]["joint"] for p in totals),
                   crossed=sum(p["maximum"]>=math.log(20) for p in totals),
                   mean_weights=[round(sum(v)/len(actors),7) for v in zip(*(p["weights"] for p in totals))])
    stats = tests(all_rows,chooser) if fixed else {}
    observed = dict(split=name, people=len(actors), track="simulated preference logs", totals=scores,
                    scenarios={g:summary(z) for g,z in grouped.items()}, selected=chooser,
                    comparisons=stats, information=details, scored=digest(totals),
                    predictions=digest([sha(p) for p in sorted((out/"predictions").glob("*.json"))]))
    save(out/"summary.json", observed)
    print(name,len(actors),len(scores),chooser,details,"inference_s",round(sum(durations),3))
    for key in ("G","H","half","mix","H_independent","centered","soft_vote",chooser):
        print(key, *[scores[key][m] for m in ("match","harm","edit_rate","delay")])
    return observed


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--split",choices=SPLITS,required=True)
    cli.add_argument("--freeze",type=Path)
    cli.add_argument("--release",action="store_true")
    args = cli.parse_args()
    if args.split in ("test","ood","bias-ood") and not (args.freeze and args.release):
        cli.error("Release and immutable definition required for unseen streams")
    if args.out.resolve().is_relative_to(ROOT):
        cli.error("External cache required")
    spec = sources()
    fixed = None
    if args.freeze:
        meta = json.loads(args.freeze.read_bytes())
        if spec != meta["sources"]:
            raise ValueError("Source changed after freeze")
        fixed = meta["external"]
    save(args.out/"definition.json", dict(split=args.split,sources=spec,fixed=fixed,
                                       python=platform.python_version()))
    run(args.split,args.out,fixed)


if __name__ == "__main__":
    main()
