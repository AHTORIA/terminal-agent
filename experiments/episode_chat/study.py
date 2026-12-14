"""Run the published R34 adapter on a loopback-only llama.cpp server.

The engine never reads the sealed world. Development uses the public worker.
Formal collection is delegated to the independent collector, in its own process.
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
import secrets
import subprocess
import sys
from time import monotonic


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
from experiments.local_endpoint import file_sha
from scripts.local_echo import port, process

PUBLIC = ROOT/"benchmarks/longitudinal_chat"
WORLD = "92c20f3458927a7df86c31808ba6579d284957e6eb82aec658f47699f6c3116a"
ASSETS = {"server":"7398415776427543d9c123a8473f20890f310d72cf6cc7500cf54266c6558ff6",
          "q4":"3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597",
          "smp":"6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
          "tokenizer":"48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26",
          "weights":"15b717c382bcb518ba457b93ea6850ede7f4f1cd8937454aa06972366cd19bcc"}
MODELS = ("q4","smp")
ARMS = ("forest","full","short","default")
TIMEOUT = 1800
MANIFEST = HERE / "files.json"
LOCK = HERE / "registration.json"


def require(test, reason):
    if not test:
        raise ValueError(reason)


def lf(path):
    return path.read_bytes().replace(b"\r\n",b"\n")


def pretty(obj):
    return (json.dumps(obj,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=2)+"\n").encode()


def digest(content):
    return sha256(content).hexdigest()


def new(path, obj):
    with path.open("xb") as out:
        out.write(pretty(obj))
        out.flush()
        os.fsync(out.fileno())


def utc():
    return datetime.now(timezone.utc).isoformat()


def environment():
    env = {k:v for k,v in os.environ.items() if not k.upper().startswith((
        "OPENAI_", "LANGCHAIN_", "LANGSMITH_", "ECHO_", "STREAMLIT_", "LLAMA_", "OTEL_",
        "HF_", "HUGGINGFACE_", "AWS_", "AZURE_", "ANTHROPIC_", "GITHUB_", "GOOGLE_"))
        and k.upper() not in {"HTTP_PROXY","HTTPS_PROXY","ALL_PROXY","PYTHONPATH","PYTHONHOME"}}
    return dict(env,NO_PROXY="127.0.0.1,localhost",LANGCHAIN_TRACING_V2="false",LANGSMITH_TRACING="false",
                TOKENIZERS_PARALLELISM="false",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
                PYTHONNOUSERSITE="1",PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1",HF_HUB_OFFLINE="1")


def assets(args, names):
    paths = dict(q4=args.q4,smp=args.smp,server=args.server,
                 tokenizer=args.encoder/"tokenizer.json",weights=args.encoder/"onnx/model_quantized.onnx")
    for name in ("server","tokenizer","weights",*names):
        require(file_sha(paths[name])==ASSETS[name],"Asset hash mismatch for "+name)


def files():
    inventory = [ROOT/p for p in ("scripts/local_echo.py","web_profiles.py","profile_vault.py","app.py",
                                   "experiments/local_endpoint.py","research/R34_METHOD.md",
                                   "research/PRE_RELEASE_R34.md")]
    inventory.extend((ROOT/"examples/emotional-companion/core").glob("*.py"))
    inventory.extend(HERE.glob("*.py"))
    inventory.extend((ROOT/"experiments/chat_referee").glob("*.py"))
    return {p.relative_to(ROOT).as_posix():digest(lf(p)) for p in sorted(set(inventory))}


def plan():
    libs = ("langchain-openai","langgraph","pydantic","openai","langchain-core","httpx","sqlcipher3",
            "numpy","onnxruntime","tokenizers","streamlit")
    return dict(experiment="R34-echo-v1",world=WORLD,assets=ASSETS,
                manifest=digest(pretty(files())),models=list(MODELS),arms=list(ARMS),
                operations_timeout_s=TIMEOUT,request_timeout_s=180,request_retries=0,
                python=platform.python_version(),dependencies={x:version(x) for x in libs},
                ctx=12288,seed=1729,max_tokens=512,temperature=.35,top_p=.9,
                profile="encrypted_automatic",max_drafts=3,threads=6,batch=3)


def pin():
    frozen = plan()
    require(lf(MANIFEST)==pretty(files()) and lf(LOCK)==pretty(frozen),"Frozen contract changed")
    return digest(lf(LOCK))


def receipt(expected):
    def git(*args):
        return subprocess.check_output(["git",*args],cwd=ROOT).decode().strip()
    require(re.fullmatch("[0-9a-f]{40}",expected or "") and git("rev-parse","HEAD")==expected
            and not git("status","--porcelain"), "Need a clean, published snapshot")


@contextmanager
def service(args):
    address = port()
    key = secrets.token_hex(32)
    url = "http://127.0.0.1:"+str(address)
    binary = getattr(args,args.model)
    command = [str(args.server.resolve()),"-m",str(binary.resolve()),"--host","127.0.0.1",
               "--port",str(address),"-c","12288","-np","1","-ngl","0" if args.cpu else "99",
               "--temp","0.35","--seed","1729","--alias","echo-qwen","-t","3" if args.cpu else "6",
               "--no-ui","--no-slots","--cache-ram","0","--no-cache-prompt","--log-disable"]
    if args.cpu:
        command.extend(["--device","none","--threads-batch","3"])
    env = environment()
    with process(command,dict(env,LLAMA_API_KEY=key),url+"/health",key) as backend:
        worker = dict(env,ECHO_STUDY_URL=url+"/v1",ECHO_STUDY_ACCESS=key,ECHO_STUDY_MODEL=args.model,
                      ECHO_STUDY_ENCODER=str(args.encoder.resolve()))
        yield worker,backend


def pilot(args, env, dest):
    """On the public development set only. Exercise the actual worker protocol."""
    from benchmarks.longitudinal_chat import api
    adapter = HERE/(args.model+"_"+args.arm+".py")
    outputs = []
    dest.mkdir(parents=True)
    new(dest/"started.json",dict(arm=args.arm,model=args.model,cpu=args.cpu,utc=utc(),assets=ASSETS))
    with (dest/"pilot.jsonl").open("xb") as journal,(dest/"meter.log").open("xb") as log:
        for j,pair in enumerate(api.dev()):
            for side in ("a","b"):
                row = pair[side]["turns"]
                lines = [json.dumps(x,ensure_ascii=True) for x in row]+['{"close":true}']
                exe = [sys.executable,"-I","-B","-X","utf8","-u",str(PUBLIC/"api.py"),"worker",str(adapter)]
                for x in row:
                    api.emit(journal,dict(event="input",obs=x,at=utc()))
                start = monotonic()
                p = subprocess.run(exe, input=("\n".join(lines)+"\n").encode(),stdout=subprocess.PIPE,stderr=log,
                                   cwd=ROOT,env=env,timeout=TIMEOUT)
                msgs = [json.loads(line) for line in p.stdout.splitlines()]
                for msg in msgs:
                    api.emit(journal,dict(event="worker",result=msg,at=utc()))
                require(p.returncode==0 and len(msgs)==2+len(row) and msgs[0]=={"ready":True}
                        and msgs[-1]=={"closed":True},"Worker failed on public content")
                replies = [m["text"] for m in msgs[1:-1]]
                outputs.append(dict(id=pair["id"],side=side,turns=len(row),seconds=monotonic()-start,
                                    delivered=sum(bool(x.strip()) for x in replies)))
                print(pair["id"],side,len(row),outputs[-1]["delivered"],round(outputs[-1]["seconds"],2),flush=True)
                if args.limit and len(outputs)>=args.limit:
                    return outputs
    return outputs


def record_for(args, arm):
    label = args.model+"_"+arm
    adapter = HERE/(label+".py")
    return dict(arm=arm, model=args.model, head=args.receipt, registration=args.pin, timeout=TIMEOUT,
                weights=ASSETS[args.model], manifest=digest(lf(MANIFEST)), world=WORLD,
                adapter=adapter.relative_to(ROOT).as_posix(), adapter_sha256=digest(lf(adapter)))


def check_record(spec, launch, audit):
    """A swapped model, timeout or adapter must fail even for a sealed trajectory."""
    b = launch["binding"]
    require(all(b[k]==spec[k] for k in ("adapter","timeout","world")), "Unexpected launch binding")
    require(b["implementation"]==audit["implementation"], "Implementation mismatch")
    require(b.get("python")==platform.python_version(), "Python runtime changed")
    require(audit["started"] in range(61),"Invalid count")
    if audit["sealed"]:
        require(audit["started"]==audit["attempted"]==60 and audit["successful"]+audit["failed"]==60,
                "Invalid final counts")


def audit_run(folder):
    from experiments.chat_referee import referee
    return referee.receipt(folder,partial=True)


def inspect(root, label, record, *, finalize):
    """Only inspect launch/seal metadata. The blind referee later checks each journal."""
    folder = root/label
    start = root/(label+"_receipt.json")
    launch = folder/"launch.json"
    end = root/(label+"_closed.json")
    original = json.loads(start.read_bytes())
    require(original["binding"]==record,"Different run identity")
    checked = audit_run(folder)
    check_record(record,json.loads(launch.read_bytes()),checked)
    identity = dict(start=digest(start.read_bytes()), launch=digest(launch.read_bytes()),
                    binding=checked["binding"], run=original["run"])
    first = root/(label+"_bound.json")
    if not first.exists():
        require(finalize and not end.exists(),"Unbound attempt requires explicit recovery")
        new(first,identity)
    require(json.loads(first.read_bytes())==identity,"Start or launch changed")
    if checked["sealed"]:
        closure = dict(identity=identity,receipt=checked,seal=digest((folder/"complete.json").read_bytes()))
        if not end.exists():
            require(finalize,"Missing closing receipt")
            new(end,dict(closure=closure,utc=utc()))
        require(json.loads(end.read_bytes())["closure"]==closure,"Completion data changed")
    else:
        require(not end.exists(),"Previously sealed run lost its completion record")
    return checked


def invoke(args,arm,env,root,backend):
    label = args.model+"_"+arm
    dest = root/label
    meta = root/(label+"_receipt.json")
    record = record_for(args,arm)
    if meta.exists():
        prior = json.loads(meta.read_bytes())
        require(args.resume and prior["binding"]==record, "Existing model or arm: check before resuming")
    else:
        require(not dest.exists(), "No adoption of an unknown run")
        new(meta,dict(binding=record,started=utc(),run=secrets.token_hex(24)))
    if dest.exists():
        previous = inspect(root,label,record,finalize=True)
        count = previous["started"]
        if previous["sealed"]:
            print(label,"complete",digest(lf(root/(label+"_closed.json"))),flush=True)
            return
    else:
        require(not (root/(label+"_bound.json")).exists(), "Loss of prior cases")
        count = 0
    target = min(60,count+args.limit) if args.limit else 60
    while True:
        receipt(args.receipt)
        require(args.pin==pin() and backend.poll() is None,"Launcher or model changed")
        size = min(3,max(1,target-count))
        cmd = [sys.executable,"-I","-B","-X","utf8","-u",str(PUBLIC/"collect.py"),
               "--adapter",str(ROOT/record["adapter"]),"--manifest",str(MANIFEST),
               "--pin",record["manifest"],"--world",WORLD,"--out",str(dest),
               "--timeout",str(TIMEOUT)]
        if count+size<60:
            cmd.extend(["--limit",str(size)])
        if dest.exists():
            cmd.append("--resume")
        print(label,"attempt",count,size,utc(),flush=True)
        with (root/(label+"_progress.log")).open("ab") as log:
            p = subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        require(p.returncode==0,"Collector stopped. Preserve the log and check the existing directory.")
        receipt(args.receipt)
        require(args.pin==pin(),"Files changed during batch")
        checked = inspect(root,label,record,finalize=True)
        require(backend.poll() is None,"The model stopped during the batch. Preserve all attempts.")
        if checked["sealed"]:
            print(label,"sealed",digest(lf(root/(label+"_closed.json"))),utc(),flush=True)
            return
        require(count<checked["started"]<=count+size,"No progress or unexpected batch size")
        count = checked["started"]
        if args.limit and count==target:
            print(label,"partial",count,utc(),flush=True)
            return


def collect_receipts(args):
    """One registration-bound result without opening any answer text."""
    require(args.root and args.pin==pin(), "Check registration before verifying the eight arms")
    receipt(args.receipt)
    root = args.root.resolve()
    require(not root.is_relative_to(ROOT), "Use external run directory")
    bindings, seals = {}, {}
    for model in MODELS:
        for arm in ARMS:
            args.model = model
            label = model+"_"+arm
            record = record_for(args,arm)
            checked = inspect(root,label,record,finalize=False)
            require(checked["sealed"],"All eight closures required")
            bindings[label] = dict(world=WORLD, implementation=checked["implementation"],
                                    adapter=record["adapter"],timeout=TIMEOUT,python=platform.python_version())
            seals[label] = digest(lf(root/(label+"_closed.json")))
    serial = pretty(dict(registration=args.pin,head=args.receipt,registry=digest(pretty(bindings)),
                         closures=seals))
    for dest,body in ((root/"registry.json",pretty(bindings)),(root/"evidence.json",serial)):
        if not dest.exists():
            new(dest,json.loads(body))
        require(lf(dest)==body, "Prior registry or release changed")
    print("R34 evidence",digest(serial),"registry",digest(pretty(bindings)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command",choices=("preflight","freeze","pin","pilot","run","verify"))
    for key in ("server","q4","smp","encoder","root"):
        parser.add_argument("--"+key,type=Path)
    parser.add_argument("--model",choices=MODELS)
    parser.add_argument("--arm",choices=ARMS)
    parser.add_argument("--cpu",action="store_true")
    parser.add_argument("--limit",type=int)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--pin")
    parser.add_argument("--receipt")
    parser.add_argument("--allow-social",action="store_true")
    args = parser.parse_args()
    cmd = args.command
    if cmd=="verify":
        collect_receipts(args)
        return
    if cmd=="preflight":
        assets(args,MODELS)
        print("Validated five offline assets", WORLD)
        return
    if cmd in ("freeze","pin"):
        if cmd=="freeze":
            meta = plan()
            new(MANIFEST,files())
            new(LOCK,meta)
        print("R34",pin(),"files",digest(lf(MANIFEST)))
        return
    require(args.model and args.root and (args.limit is None or args.limit>0),"Choose a model and output directory")
    root = args.root.resolve()
    require(ROOT not in root.parents and root!=ROOT,"Use an external directory")
    if cmd=="pilot":
        require(args.arm and not root.exists(),"Pilot requires a fresh directory and one arm")
    else:
        require(args.allow_social and not args.cpu and args.pin==pin(),"Check the public registration")
        receipt(args.receipt)
        require(args.arm or not args.limit,"Limit requires a named arm")
        root.mkdir(parents=True,exist_ok=True)
    assets(args,[args.model])
    with service(args) as (env,backend):
        if cmd=="pilot":
            result = pilot(args,env,root)
            new(root/"completed.json",dict(utc=utc(),development=result))
            return
        for arm in (args.arm,) if args.arm else ARMS:
            require(backend.poll() is None,"Backend exited during sealed collection")
            invoke(args,arm,env,root,backend)


if __name__=="__main__":
    main()
