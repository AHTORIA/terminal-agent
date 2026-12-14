"""One-pass R36 collectors, independently verifiable before any labels are opened.

Formal predictions require a published registration, a clean copy and explicit
permission. Nothing here uploads data. CPU and GPU panels share no observations
or features between requests. Their separate journals are joined after capture.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from time import monotonic


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE = ROOT / "examples/emotional-companion"
sys.path[:0] = [str(HERE), str(ROOT / "experiments"), str(CORE), str(ROOT)]
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from benchmarks.episode_choices import api
import proposals as q
import rankings as rank
from local_endpoint import disable_external, file_sha, serve
from fetch_encoders import fetch


PANEL = {"cpu":rank.CPU, "q4":q.ARMS}
FIRST = {"cpu":"forest","q4":"robust"}
PINS = {"server":"7398415776427543d9c123a8473f20890f310d72cf6cc7500cf54266c6558ff6",
        "q4":"3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"}
LOCK = HERE / "registration.json"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def write_new(path, obj):
    with path.open("xb") as fp:
        fp.write(api.encode(obj)+b"\n")
        fp.flush()
        os.fsync(fp.fileno())


def read(path):
    return json.loads(path.read_bytes())


def utc():
    return datetime.now(timezone.utc).isoformat()


def registration():
    files = [ROOT / p for p in ("experiments/encoders.py","experiments/fetch_encoders.py",
             "experiments/encoders.json","experiments/local_endpoint.py",
             "research/PRE_RELEASE_R36.md","research/R36_METHOD.md")]
    files.extend(HERE.glob("*.py"))
    files.extend((CORE / "core").glob("*.py"))
    files.extend([ROOT / "experiments/episode_challenger/rival.py", ROOT / "research/R36_CHALLENGE.md"])
    versions = {pkg: version(pkg) for pkg in ("numpy","scipy","rank-bm25","onnxruntime","tokenizers",
                                             "pydantic","langgraph","langchain-core")}
    paths = {p.relative_to(ROOT).as_posix():sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
             for p in sorted(set(files))}
    return dict(study="R36-selection-v1",world=api.freeze(),code=paths,packages=versions,
                python=platform.python_version(), assets=PINS, arms={k:list(v) for k,v in PANEL.items()},
                reference=FIRST, context=q.CONTEXT, draw_limit=q.LIMIT,
                seed=q.SEED, timeout=q.TIMEOUT, input=api.map_summary())


def clean_tree(receipt):
    require(re.fullmatch("[a-f0-9]{40}", receipt or ""), "Need published commit")
    def git(*args):
        return subprocess.check_output(["git",*args], cwd=ROOT).decode().strip()
    require(git("rev-parse","HEAD")==receipt and not git("status","--porcelain"),
            "Run from a clean published snapshot")


def authorize(args):
    if args.split == "dev":
        return "development-only"
    require(args.preregistered and args.pin and api.digest(read(LOCK))==args.pin,
            "Must use the published plan hash after independent verification")
    require(registration()==read(LOCK), "Software, environment, protocol or code differs from registration")
    clean_tree(args.receipt)
    return args.pin


def check_assets(args, which):
    if which == "cpu":
        for name in (rank.BGE_ZH, rank.RERANK):
            fetch(args.encoders, name, offline=True)
    else:
        for name, expected in PINS.items():
            require(file_sha(getattr(args,name))==expected, "Wrong local model or binary")


@contextmanager
def runner(args, which):
    check_assets(args,which)
    if which=="cpu":
        yield rank.Rankers(args.encoders)
    else:
        with serve(args.server, args.q4, seed=q.SEED,ctx=q.CONTEXT,threads=6) as (address,key,child):
            yield q.Panel(address,key)


def wrap_predictions(outputs, n, names):
    require(set(outputs)==set(names), "Unexpected decision names")
    return {k:api.normalize(outputs[k], n) for k in names}


def capture_panel(folder, split, which, panel, *, plan, receipt):
    """One primary call per observation. Log all matched decisions before returning."""
    names = PANEL[which]
    primary = FIRST[which]
    write_new(folder/"started.json",dict(panel=which,split=split,plan=plan,head=receipt,
                                         utc=utc(),arms=list(names)))
    start = monotonic()
    count = 0
    with (folder/"sidecar.jsonl").open("xb") as sink:
        def callback(obs):
            nonlocal count
            n = len(obs["history"])
            try:
                outputs, trace = panel(obs)
                pred = wrap_predictions(outputs,n,names)
            except Exception as exc:
                outputs = dict.fromkeys(names,None)
                pred = wrap_predictions(outputs,n,names)
                trace = {"error":type(exc).__name__}
            item = dict(obs=obs, obs_sha256=api.digest(obs), n=n, predictions=pred, trace=trace)
            sink.write(api.encode(item)+b"\n")
            sink.flush()
            os.fsync(sink.fileno())
            count += 1
            if count % 10 == 0:
                print(which, count, round(monotonic()-start,2), flush=True)
            return outputs[primary]
        rows = api.evaluate(split,{primary:callback}, preregistered=split=="test",
                            journal=folder/"journal.jsonl")
    write_new(folder/"reference.json",rows)
    fields = ("started.json","journal.jsonl","sidecar.jsonl","reference.json")
    finish = dict(rows=count,seconds=monotonic()-start,utc=utc(),sha256={f:file_sha(folder/f) for f in fields})
    write_new(folder/"completed.json",finish)
    return finish


def validate_panel(folder, split, which, plan):
    start = read(folder/"started.json")
    require((start["panel"],start["split"],start["plan"])==(which,split,plan),"Wrong run")
    finish = read(folder/"completed.json")
    require(set(finish["sha256"])=={"started.json","journal.jsonl","sidecar.jsonl","reference.json"},
            "Wrong file set")
    require(all(file_sha(folder/f)==h for f,h in finish["sha256"].items()),"Changed record")
    primary, names = FIRST[which], PANEL[which]
    require(start["arms"]==list(names),"Unexpected method order")
    rows = read(folder/"reference.json")
    api.verify(split,rows,preregistered=split=="test")
    log = [json.loads(line) for line in (folder/"journal.jsonl").read_bytes().splitlines()]
    trace = [json.loads(line) for line in (folder/"sidecar.jsonl").read_bytes().splitlines()]
    require(len(log)==2*len(rows)==2*len(trace)==2*finish["rows"],"Interrupted panel")
    expanded = []
    for i,(row,data) in enumerate(zip(rows,trace,strict=True)):
        begin,end = log[2*i:2*i+2]
        obs = row["obs_sha256"]
        require(obs==data["obs_sha256"]==api.digest(data["obs"]) and len(data["obs"]["history"])==data["n"],
                "Unbound observation or length")
        require(begin==dict(event="start",obs_sha256=obs,method=primary),"Wrong request ledger")
        require(end==dict(event="end",obs_sha256=obs,method=primary,ns=end["ns"],
                          prediction=row["predictions"][primary]) and type(end["ns"])==int and end["ns"]>0,
                "Wrong output ledger")
        values = data["predictions"]
        require(set(values)==set(names) and values[primary]==end["prediction"],"Panel mismatch")
        if "error" in data["trace"]:
            require(all(t["failed"] for t in values.values()),"Invalid error fallback")
        elif which == "q4":
            calls = data["trace"]["calls"]
            q.check_calls(data["obs"],calls)
            outputs, check = q.decide(calls,data["n"])
            require(values["robust"]==values["veto_count"]==values["no_exclusion"],
                    "Violation of the registered reduction")
            if values["robust"]!=values["average"]:
                require(not values["robust"]["indices"] and values["average"]["indices"]
                        and not any(values[k]["failed"] for k in ("average","robust")),
                        "Violation of the abstention property")
            require(check==data["trace"]["certificate"] and wrap_predictions(outputs,data["n"],names)==values,
                    "Downstream policies did not consume the same proposals")
        else:
            x = data["trace"]["trace"]
            outputs,reconstructed = rank.replay(data["obs"],x)
            require(api.digest(reconstructed["trace"])==api.digest(x)
                    and wrap_predictions(outputs,data["n"],names)==values, "CPU feature replay mismatch")
            require(len(x["cross"])==len(x["sparse"])==len(x["cosine"])==data["n"],"Incomplete features")
            require(len(x["filtered_cross"])==len(x["filtered_cosine"])==len(x["allowed"]),"Incomplete projection")
        expanded.append(dict(obs_sha256=obs,predictions=values))
    integrity = api.verify(split,expanded,preregistered=split=="test")
    return expanded, dict(panel=which,predictions=api.digest(expanded),receipt=api.digest(finish),
                          integrity=integrity,head=start["head"])


def merged(root, split, plan):
    cpu,a = validate_panel(root/"cpu",split,"cpu",plan)
    llm,b = validate_panel(root/"q4",split,"q4",plan)
    require(a["head"]==b["head"],"Different snapshots")
    rows = []
    for x,y in zip(cpu,llm,strict=True):
        require(x["obs_sha256"]==y["obs_sha256"],"Unpaired")
        require(not (x["predictions"].keys() & y["predictions"].keys()),"Overlapping method names")
        rows.append(dict(obs_sha256=x["obs_sha256"],predictions=x["predictions"]|y["predictions"]))
    result = api.verify(split,rows,preregistered=split=="test")
    proof = dict(study=plan,split=split,cpu=a,q4=b,verification=result,predictions=api.digest(rows))
    return rows,proof


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("pin","freeze","preflight","capture","verify","release","check"))
    p.add_argument("--split", choices=("dev","test"),default="dev")
    p.add_argument("--panel", choices=tuple(PANEL))
    p.add_argument("--root",type=Path)
    p.add_argument("--server",type=Path)
    p.add_argument("--q4",type=Path)
    p.add_argument("--encoders",type=Path)
    p.add_argument("--pin")
    p.add_argument("--receipt")
    p.add_argument("--proof")
    p.add_argument("--preregistered",action="store_true")
    args = p.parse_args()
    disable_external()
    cmd = args.command
    if cmd in ("freeze","pin"):
        reg = registration()
        if cmd=="freeze":
            write_new(LOCK,reg)
        require(read(LOCK)==reg,"Registration changed")
        print(api.digest(reg))
        return
    if cmd=="preflight":
        check_assets(args,"cpu")
        check_assets(args,"q4")
        print(api.freeze(),api.map_summary())
        return
    root = args.root.resolve()
    require(cmd=="check" or (root!=ROOT and ROOT not in root.parents),"Choose independent external directory")
    plan = authorize(args)
    if cmd=="capture":
        require(args.panel is not None,"Panel required")
        dest = root / args.panel
        require(not dest.exists(),"Never overwrite a started evaluation")
        with runner(args,args.panel) as engine:
            dest.mkdir(parents=True)
            finish = capture_panel(dest,args.split,args.panel,engine,plan=plan,receipt=args.receipt or "dev")
        require(authorize(args)==plan,"Registration changed during capture")
        _,summary = validate_panel(dest,args.split,args.panel,plan)
        require(summary["head"]==(args.receipt or "dev"),"Wrong capture snapshot")
        print(finish["rows"],api.digest(summary))
        return
    rows,proof = merged(root,args.split,plan)
    if args.split=="test":
        require(proof["cpu"]["head"]==proof["q4"]["head"]==args.receipt, "Wrong scoring snapshot")
    if cmd=="verify":
        write_new(root/"predictions.json",rows)
        write_new(root/"proof.json",proof)
        print("Prediction proof",api.digest(proof))
        return
    require(args.proof==api.digest(proof) and read(root/"proof.json")==proof
            and read(root/"predictions.json")==rows,"Verify both complete journals and fix their digest first")
    if cmd=="release":
        require(not (root/"opened.json").exists(),"No duplicate openings")
        write_new(root/"opened.json",dict(utc=utc(),proof=args.proof))
    else:
        require(read(root/"opened.json")["proof"]==args.proof,"Wrong release")
    report = api.grade(args.split,rows,preregistered=args.split=="test")
    from compare import analyze
    results = analyze(report)
    for key,data in (("grades",report),("contrasts",results)):
        path = root/(key+".json")
        if cmd=="release":
            write_new(path,data)
        require(read(path)==data,"Released result does not replay")
        print(key,api.digest(data))


if __name__=="__main__":
    main()
