"""Independent R33 formal run and read-only replay. No access to generative internals."""
from pathlib import Path
from hashlib import sha256
from datetime import datetime,timezone
import json
import argparse
import platform
import re
import os
import sys
import subprocess
import time

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
PIN=HERE/"registration.json"
sys.path.insert(0,str(ROOT))
from benchmarks.horizon_shift import api
from experiments.horizon_design.methods import METHODS
from experiments.horizon_design.analysis import report,timing
import numpy as np
import scipy


def require(ok,description):
    if not ok:
        raise ValueError(description)


def digest(x):
    return sha256(api.encode(x)).hexdigest()


def write(path,data):
    with path.open("xb") as stream:
        stream.write(api.encode(data)+b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def read(path):
    return json.loads(path.read_bytes())


def utc():
    return datetime.now(timezone.utc).isoformat()


def identity():
    files=[p for f in ("horizon_design","horizon_controls","horizon_review","horizon_critique")
           for p in (ROOT/"experiments"/f).glob("*.py")]
    files.extend([HERE/"selection.json",ROOT/"experiments/observability_controls/methods.py"])
    files.extend(ROOT/"experiments"/"partial_feedback"/p for p in ("methods.py","envelope.py","frontier.py"))
    files.extend((ROOT/"experiments/horizon_controls").glob("*.json"))
    files.extend(ROOT/"research"/f for f in ("R33_METHOD.md","PRE_RELEASE_R33.md","R33_REFEREE.md",
                                             "R33_CONTROL.md","R33_CRITIQUE.md"))
    return dict(challenge=api.freeze(),files={p.relative_to(ROOT).as_posix():
                sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for p in files},
                order=list(METHODS),python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__)


def verify_lock(token=None):
    frozen=read(PIN)
    require(digest(frozen)==token or token is None,"pin not found")
    require(identity()==frozen,"restore the registered files and versions first")
    return digest(frozen)


def boundary(receipt):
    require(bool(re.fullmatch("[0-9a-f]{40}",receipt or "")),"need full public receipt")
    command=["git","-C",str(ROOT)]
    here=subprocess.check_output(command+["rev-parse","HEAD"],text=True).strip()
    require(here==receipt,"expected an independent clean checkout of the public release")
    require(not subprocess.check_output(command+["status","--porcelain"]),"dirty checkout")


def single_thread():
    for name in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
        require(os.environ.get(name)=="1","set "+name+"=1")


def collect(where, split, lock, receipt):
    single_thread()
    if split=="test":
        boundary(receipt)
        require(lock==verify_lock(lock),"missing lock")
    where.mkdir(exist_ok=False,parents=True)
    write(where/"started.json",dict(split=split,registered=lock,head=receipt,start=utc(),
            python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,order=list(METHODS)))
    submitted=0
    before=time.perf_counter()
    def wrap(fn):
        def call(observation):
            nonlocal submitted
            submitted+=1
            # No labels, cases, model outputs, intermediate scores or costs per method.
            if submitted%(len(METHODS)*50)==0:
                print(f"callbacks {submitted} elapsed {time.perf_counter()-before:.1f}s",flush=True)
            return fn(observation)
        return call
    elapsed={}
    rows=api.evaluate(split,{k:wrap(v) for k,v in METHODS.items()},
                      timings=elapsed,preregistered=split=="test")
    seconds=time.perf_counter()-before
    # Write all raw records before post-processing. Neither timing nor score
    # failures can trigger a new call to a method.
    write(where/"predictions.json",rows)
    write(where/"timings.json",elapsed)
    write(where/"completed.json",dict(end=utc(),seconds=seconds,callbacks=submitted,
                 rows=len(rows),predictions=digest(rows),timings=digest(elapsed)))
    if split=="test":
        require(lock==verify_lock(lock),"software changed")
        boundary(receipt)


def verify(where,*,publish=False):
    start=read(where/"started.json")
    done=read(where/"completed.json")
    rows=read(where/"predictions.json")
    timings=read(where/"timings.json")
    split=start["split"]
    require(split in ("test","dev"),"unknown split")
    require(done["predictions"]==digest(rows) and done["timings"]==digest(timings),"data mismatch")
    require(start["order"]==list(METHODS) and done["rows"]==len(rows)
            and done["callbacks"]==len(METHODS)*len(rows),"method count")
    require(set(timings)==set(METHODS) and all(len(seq)==len(rows) and
            all(isinstance(x,int) and x>=0 for x in seq) for seq in timings.values()),"timing count")
    if split=="test":
        require(start["registered"]==verify_lock(),"unregistered report")
    audit=api.verify(split,rows,preregistered=split=="test")
    require(audit["records_sha256"]==digest(rows),"row identity")
    table=report(rows,audit)
    cost=timing(timings)
    for name,obj in (("analysis",table),("cost",cost)):
        dest=where/(name+".json")
        if publish and not dest.exists():
            write(dest,obj)
        require(read(dest)==obj,"report changed: "+name)
    print(split,len(rows),audit["records_sha256"],digest(table),flush=True)
    print("gates",{t:v["passed"] for t,v in table["contrasts"].items()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["prepare","pin","dev","run","check","finish"])
    parser.add_argument("--folder",type=Path)
    parser.add_argument("--registered")
    parser.add_argument("--receipt")
    a=parser.parse_args()
    single_thread()
    if a.command=="prepare":
        write(PIN,identity())
    if a.command in ("pin","prepare"):
        print(verify_lock(a.registered))
        return
    require(a.folder is not None,"choose an output directory")
    if a.command in ("dev","run"):
        collect(a.folder,"dev" if a.command=="dev" else "test",a.registered,a.receipt)
    verify(a.folder,publish=a.command!="check")


if __name__=="__main__":
    main()
