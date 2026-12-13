"""Commit a development-only freeze, then release and reproduce a separate benchmark.

Use --report to recompute all comparisons offline, without constructing any worlds.
"""
from __future__ import annotations

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE))
import analysis as stats
import panel

STREAM="experiments/stability_world/stream.py"
WORLD="4c1290e4e2f4ff57333f43283ef246a43810a019d0794acc8e6f2666d56984ad"
LOCK=HERE/"lock.json"
SOURCES=(
    "examples/emotional-companion/core/__init__.py",
    "examples/emotional-companion/core/credit_bounds.py",
    "examples/emotional-companion/core/credit.py",
    "examples/emotional-companion/core/relative.py",
    "examples/emotional-companion/core/cycles.py",
    "experiments/stability/recourse.py",
    "experiments/stability/policy.py",
    "experiments/stability/matched.py",
    "experiments/stability/panel.py",
    "experiments/stability/thresholds.json",
    "experiments/stability/analysis.py",
    "experiments/stability/trial.py",
    "experiments/stability_compare/policy.py",
    "experiments/procedure_b5/upstream/__init__.py",
    "experiments/procedure_b5/upstream/gates.py",
    "experiments/procedure_b5/policy.py",
    "experiments/procedure_b5/__init__.py",
    "experiments/feedback/players.py",
    "experiments/relative/predict.py",
    "experiments/feedback_review/matched.py",
    "experiments/order/methods.py",
    "experiments/stability_world/PROTOCOL.md",
    "research/PRE_RELEASE_R21.md",
)
SPLITS={"dev":(48,8,48,False),"dev-null":(40,10,48,True),
        "test":(192,24,80,False),"null":(192,32,80,True)}


def fingerprint(path):
    return sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def signature():
    own={Path(m.__file__).resolve().relative_to(ROOT).as_posix() for m in sys.modules.values()
         if getattr(m,"__file__",None) and Path(m.__file__).is_file() and
         Path(m.__file__).resolve().is_relative_to(ROOT)}
    if extra:=own-{STREAM,*SOURCES}:
        raise ValueError("Untracked imports "+str(sorted(extra)))
    return dict(files={s:fingerprint(ROOT/s) for s in SOURCES},independent_world={STREAM:WORLD},
                numpy=stats.np.__version__,python=list(sys.version_info[:3]),
                splits=SPLITS,comparisons=stats.CLAIMS,seed=stats.SEED)


def verify(expected,*,world=False):
    if fingerprint(LOCK)!=expected:
        raise ValueError("Wrong release digest")
    if panel.digest(signature())!=panel.digest(json.loads(LOCK.read_bytes())):
        raise ValueError("Reproduce in the frozen source tree and environment")
    if world and fingerprint(ROOT/STREAM)!=WORLD:
        raise ValueError("Independent data source changed")


def compact(rows):
    """Lossless column names once per method, including occasional missing counters."""
    fields={k:sorted(set().union(*(r["methods"][k] for r in rows))) for k in sorted(rows[0]["methods"])}
    return dict(fields=fields,people=[dict({k:v for k,v in row.items() if k!="methods"},
                    counts=[[row["methods"][k].get(f) for f in names] for k,names in fields.items()])
                    for row in rows],digest=panel.digest(rows))


def restore(data):
    rows=[]
    for person in data["people"]:
        row={k:v for k,v in person.items() if k!="counts"}
        row["methods"]={k:{name:z for name,z in zip(data["fields"][k],v,strict=True) if z is not None}
                        for k,v in zip(sorted(data["fields"]),person["counts"],strict=True)}
        rows.append(row)
    if panel.digest(rows)!=data["digest"]:
        raise ValueError("Counter receipt mismatch")
    return rows


def validate(rows,split):
    people,n,days,null=SPLITS[split]
    stats.validate(rows,people=people,per_scene=n,days=days,null=null)


def report(data,where,*,create):
    def check(file,obj):
        if create:
            panel.store(where/file,obj)
        elif panel.digest(json.loads((where/file).read_bytes()))!=panel.digest(obj):
            raise ValueError("Report differs "+file)
    label="-".join(data)
    for split,rows in data.items():
        validate(rows,split)
        packed=compact(rows)
        if restore(packed)!=rows:
            raise ValueError("Lossy archive")
        check(split+"-people.json",packed)
        check(split+"-means.json",panel.summarize(rows))
        scenes={k:panel.summarize([r for r in rows if r["scene"]==k])
                for k in sorted({r["scene"] for r in rows})}
        check(split+"-scenes.json",scenes)
    result=stats.study(*data.values())
    check(label+"-tests.json",result)
    print(label,panel.digest(result),[(e["id"],e["pass"]) for e in result["decisions"]],flush=True)


def run(args):
    if args.freeze:
        # Only the hash from the public protocol. No generator import here.
        panel.store(LOCK,signature())
        print(fingerprint(LOCK))
        return
    verify(args.sha,world=args.release)
    splits=("dev","dev-null") if args.dev else ("test","null")
    data={}
    if args.report:
        for split in splits:
            data[split]=restore(json.loads((args.report/(split+"-people.json")).read_bytes()))
        report(data,args.report,create=False)
        return
    if not args.out or args.out.resolve().is_relative_to(ROOT):
        raise ValueError("Specify an external --out")
    if args.release:
        from stability_world.stream import users
        verify(args.sha,world=True)
        plan=json.loads((HERE/"thresholds.json").read_bytes())
        for split in splits:
            print("starting",split,flush=True)
            data[split],_=panel.run(users(split),args.out/split,plan=plan)
            validate(data[split],split)
            verify(args.sha,world=True)
    elif args.archive_dev:
        for split in splits:
            data[split]=json.loads((args.out/split/"counts.json").read_bytes())
        if panel.matched.dev_fit(args.out)!=json.loads((HERE/"thresholds.json").read_bytes()):
            raise ValueError("Invalid development calibration")
    report(data,args.out/"publish",create=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cmd=cli.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--freeze",action="store_true")
    cmd.add_argument("--report",type=Path)
    cmd.add_argument("--archive-dev",action="store_true")
    cmd.add_argument("--release",action="store_true")
    cli.add_argument("--out",type=Path)
    cli.add_argument("--dev",action="store_true")
    cli.add_argument("--sha")
    a=cli.parse_args()
    if (a.archive_dev and not a.dev) or (a.dev and a.release):
        cli.error("Use --dev only with --report or --archive-dev, and always with --archive-dev")
    run(a)
