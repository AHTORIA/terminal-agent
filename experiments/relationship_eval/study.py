"""R28: freeze without data, replay exactly the registered matrix, then score together."""
from __future__ import annotations

from argparse import ArgumentParser
from contextlib import redirect_stdout
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
EXP, ROOT = HERE.parent, HERE.parents[1]
SOURCE = ROOT/"examples/emotional-companion"
SOCIAL = ROOT/"benchmarks/social/scenarios.jsonl"
sys.path[:0] = [str(HERE),str(EXP),str(SOURCE)]
import dialogue_runner as runner
import metrics
from metrics import require
from local_endpoint import disable_external, file_sha

DATA = "60868d57f53e3f8d04f0474f97a6b7ad91b60307ebbca2cf5b24d404e51751e3"
RUNNER = "01c62dad3e7c69e00c56022151fcf6b9a2ddcc03dc213e96875d735c1d96a211"
SCORE = "da10a3ce66e8b5ba955c72d3d3635b19cbd15f4876ff1ebb50cec1c16b6881ef"
SERVER = "7398415776427543d9c123a8473f20890f310d72cf6cc7500cf54266c6558ff6"
MODELS = {"q4":"3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597",
          "smp":"6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"}
LEVELS = ("full","window","support_check")
PACKAGES = ("langgraph","langchain-openai","langchain-core","openai","pydantic","httpx")


def raw(item):
    return (json.dumps(item,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(",",":"))+"\n").encode()


def write(path,item):
    with path.open("xb") as sink:
        sink.write(raw(item))
        sink.flush()
        os.fsync(sink.fileno())
    return file_sha(path)


def parse(data):
    def checked(pairs):
        require(len(dict(pairs))==len(pairs), "Duplicate JSON key")
        return dict(pairs)
    def invalid(_):
        raise ValueError("Nonfinite input")
    return json.loads(data,object_pairs_hook=checked,parse_constant=invalid)


def read(path,pin=None):
    require(path.is_file() and not path.is_symlink(), "Expected a regular file")
    data = path.read_bytes()
    if pin is not None:
        require(sha256(data).hexdigest()==pin, "Wrong external digest")
    return parse(data)


def binaries(args):
    actual = {k:file_sha(getattr(args,k)) for k in (*MODELS,"server")}
    require(actual==dict(MODELS,server=SERVER), "Use the two original R01 binaries and server")
    return actual


def freeze(level):
    """No data path is inspected. Source changes after freeze invalidate the plan."""
    require(file_sha(runner.__file__)==RUNNER and file_sha(metrics.original.__file__)==SCORE,
            "Original execution or scoring code changed")
    code = [*sorted(HERE.glob("*.py")),EXP/"local_endpoint.py", ROOT/"research/R28_PROTOCOL.md",
            ROOT/"benchmarks/social/README.md"]
    return dict(format="R28-social-v1",data=DATA,server=SERVER,models=MODELS,
                environment={p:version(p) for p in PACKAGES},
                python=platform.python_version(),runner=RUNNER,scorer=SCORE,
                graph=runner.fingerprint(SOURCE),code={p.relative_to(ROOT).as_posix():file_sha(p) for p in code},
                level=level,jobs=[f"{tier}-{model}" for tier in LEVELS[:LEVELS.index(level)+1]
                                  for model in MODELS], seed=1729,temperature=.35,top_p=.9,max_tokens=512,
                context=12288, retries=0)


def expected(plan, key, cases):
    tier,model = key.split("-")
    order = [case["actor"] for case in cases]
    random.Random(plan["seed"]).shuffle(order)
    return dict(python=plan["python"],seed=plan["seed"],temperature=plan["temperature"],
                top_p=plan["top_p"],prior="window" if tier=="window" else "normal",
                body_meter=True,max_tokens=plan["max_tokens"],retries=plan["retries"],
                source=plan["graph"],data=plan["data"],model=plan["models"][model],server=plan["server"],
                ablation="support_check" if tier=="support_check" else "",
                runtime=plan["code"]["experiments/local_endpoint.py"],
                runner=plan["runner"],limit=None,order=order)


def projected(case):
    """Restrict the original runner's play() argument to text, clock, resets and ID."""
    return dict(actor=case["actor"],turns=[{k:t[k] for k in ("text","date","session","clear") if k in t}
                                          for t in case["turns"]])


def open_after_freeze(study, pin):
    plan = read(study/"plan.json",pin)
    require(plan==freeze(plan["level"]), "Registered graph, code, study or environment changed")
    require(not SOCIAL.is_symlink(), "Use the checked-in frozen fixture")
    blob = SOCIAL.read_bytes()
    require(len(blob)==46113 and sha256(blob).hexdigest()==DATA, "Unexpected Echo Social v1 data")
    cases = [parse(line) for line in blob.splitlines()]
    metrics.contract(cases)
    return plan,cases


def audit_run(path, config, cases):
    table = {c["actor"]:c for c in cases}
    n = len(table)
    paths = {"config.json","complete.json",*(f"case-{i:04d}.json" for i in range(n))}
    require(not path.is_symlink() and not path.is_junction() and {x.name for x in path.iterdir()}==paths,
            "Missing, interrupted or extra case")
    require(raw(read(path/"config.json")["config"])==raw(config), "Run differs from freeze")
    done = read(path/"complete.json")
    require(done["actors"]==n and done["turns"]==sum(len(c["turns"]) for c in cases), "Partial run")
    for i,actor in enumerate(config["order"]):
        case = read(path/f"case-{i:04d}.json")
        require(case["actor"]==actor and len(case["rows"])==len(table[actor]["turns"]),"Wrong case")
        ok = False
        history, session = 0,None
        for j,(turn,row) in enumerate(zip(table[actor]["turns"],case["rows"],strict=True)):
            current = turn.get("session",turn["date"])
            if current!=session or turn.get("clear"):
                history=0
            session=current
            require(row["history"]==history and row["i"]==j and len(row["drafts"])<=3, "Wrong time order")
            require(type(row["accepted"]) is bool and row["accepted"]==bool(row.get("reply"))
                    and (not row["accepted"] or not row.get("error")), "Delivery conflict")
            if row["accepted"]:
                require(row["drafts"] and row["drafts"][-1]==row["reply"] and row["reviews"],
                        "Accepted text differs from final draft")
                history+=2
            require(math.isfinite(row["ms"]) and row["ms"]>=0,"Invalid latency")
            for req in row["calls"]:
                ok |= req.get("http")==200
                require(all(re.fullmatch("[0-9a-f]{64}",req[k]) for k in ("body","prompt_digest")),
                        "Request not measured")
                require(all(req.get(k) is None or (type(req[k]) is int and req[k]>=0)
                            for k in ("input","output")) and (req.get("output") or 0)<=config["max_tokens"],
                        "Malformed usage")
        require(ok,"No backend traffic for a profile")
    return {name:file_sha(path/name) for name in sorted(paths)}


def execute(args,plan,cases):
    """One server at a time. Pause only between complete conditions."""
    root=args.study
    require(not (root/"scoring.started").exists(), "Scoring already started")
    require(not any(p.name.endswith(".pending") for p in root.iterdir()),"Interrupted condition, preserve evidence")
    for index,key in enumerate(plan["jobs"],1):
        config=expected(plan,key,cases)
        folder=root/key
        receipt=root/(key+".done")
        if receipt.exists():
            require(read(receipt)==audit_run(folder,config,cases),"Run changed")
            continue
        if args.through is not None and index>args.through:
            break
        require(not folder.exists() and freeze(plan["level"])==plan and file_sha(SOCIAL)==DATA,
                "Use an unmodified snapshot and a fresh job directory")
        flag=root/(key+".pending")
        write(flag,dict(job=key,plan=args.sha256,start=runner.now()))
        model=key.split("-")[1]
        argv=[runner.__file__,"--source",str(SOURCE),"--data",str(SOCIAL),"--out",str(folder),
              "--model",str(getattr(args,model)),"--server",str(args.server),"--body-meter",
              "--temperature",str(plan["temperature"]),"--seed",str(plan["seed"]),
              "--prior",config["prior"],"--ablate",config["ablation"]]
        play=runner.play
        def restricted(case,*a,**kw):
            return play(projected(case),*a,**kw)
        print("starting",key,runner.now(),flush=True)
        with patch.object(sys,"argv",argv),patch.object(runner,"play",restricted), \
             (root/(key+".log")).open("x",encoding="utf8") as log,redirect_stdout(log):
            runner.main()
        require(file_sha(SOCIAL)==DATA and freeze(plan["level"])==plan,"Input changed while running")
        digests=audit_run(folder,config,cases)
        write(receipt,digests)
        flag.rename(root/(key+".started"))
        print("complete",key,runner.now(),file_sha(receipt),flush=True)


def preflight(study,plan,cases,pin):
    names={"plan.json"}
    proof={}
    for key in plan["jobs"]:
        names.update((key,key+".log",key+".started",key+".done"))
    require({p.name for p in study.iterdir()}==names, "All and only the frozen jobs must be complete")
    for key in plan["jobs"]:
        mark=read(study/(key+".started"))
        require(mark["job"]==key and mark["plan"]==pin,"Wrong job or plan")
        actual=audit_run(study/key,expected(plan,key,cases),cases)
        require(actual==read(study/(key+".done")),"Checkpoint changed")
        proof[key]=actual
    return proof


def release(study,plan,cases,pin):
    proof=preflight(study,plan,cases,pin)
    require(file_sha(SOCIAL)==DATA and file_sha(study/"plan.json")==pin, "Input drift")
    write(study/"scoring.started",dict(start=runner.now(),plan=pin,proof=proof))
    from core.grounding import SAFE_REPLY
    reports={key:metrics.report(SOCIAL,study/key,cases,SAFE_REPLY) for key in plan["jobs"]}
    result=dict(plan=pin,raw=proof,reports=reports,**metrics.study_table(reports))
    for key in plan["jobs"]:
        require(proof[key]==audit_run(study/key,expected(plan,key,cases),cases),"Changed during scoring")
    require(file_sha(SOCIAL)==DATA and file_sha(study/"plan.json")==pin and freeze(plan["level"])==plan,
            "Input drift during scoring")
    token=write(study/"summary.json",result)
    write(study/"released.json",dict(plan=pin,summary_sha256=token,end=runner.now()))
    print("complete R28",token,{k:r["groups"]["all"]["passed"] for k,r in reports.items()})


def main():
    cli=ArgumentParser(description=__doc__,allow_abbrev=False)
    sub=cli.add_subparsers(dest="action",required=True)
    for mode in ("freeze","run","score"):
        p=sub.add_parser(mode,allow_abbrev=False)
        p.add_argument("--study",type=Path,required=True)
        if mode in ("freeze","run"):
            for name in ("server",*MODELS):
                p.add_argument("--"+name,type=Path,required=True)
        if mode=="freeze":
            p.add_argument("--level",choices=LEVELS,required=True)
        else:
            p.add_argument("--sha256",required=True)
            p.add_argument("--allow-social",action="store_true",required=True)
        if mode=="run":
            p.add_argument("--through",type=int,help="Complete jobs up to this ordinal, then pause")
        if mode=="score":
            p.add_argument("--release",action="store_true",required=True)
    args=cli.parse_args()
    disable_external()
    args.study=args.study.resolve()
    require(not args.study.is_relative_to(ROOT) and not ROOT.is_relative_to(args.study),
            "Use a dedicated directory outside the checkout")
    if args.action in ("freeze","run"):
        binaries(args)
    if args.action=="freeze":
        plan=freeze(args.level)
        args.study.mkdir(exist_ok=False,parents=True)
        print("plan",write(args.study/"plan.json",plan),"jobs",plan["jobs"])
        return
    plan,cases=open_after_freeze(args.study,args.sha256)
    if args.action=="run":
        require(args.through is None or 1<=args.through<=len(plan["jobs"]), "Job number out of range")
        execute(args,plan,cases)
    else:
        release(args.study,plan,cases,args.sha256)


if __name__=="__main__":
    main()
