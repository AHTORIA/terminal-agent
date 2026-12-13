"""Export a fresh, narrowly scoped copy at the published R28 registration.

This recreates historical line endings in the copy only. It does not invoke a
model, parse test prompts, edit the checkout, or alter the frozen manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
REV = "1ef08cbbc6e8257d4a9520ab55d64314fcb460b6"
PLAN = "381abe06b13af568e4ca04605006ed1525e87ce0524e7d25541cdd95d6d5a754"
RUN = "experiments/relationship_eval"
CORE = "examples/emotional-companion/core"
FILES = [RUN, CORE, "experiments/local_endpoint.py", "experiments/dialogue_runner.py",
         "experiments/dialogue_score.py", "experiments/paired.py",
         "results/r01-base-s/summary.json","results/r01-base-b/summary.json",
         "experiments/live_review/fixtures.py", "benchmarks/social", "research/R28_PROTOCOL.md"]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def export(dest, ref):
    if not ref.isalnum() or len(ref) > 40 or len(ref) < 7 or any(x not in "0123456789abcdef" for x in ref):
        raise ValueError("Expected a Git object name in hex")
    if dest.exists() or dest.resolve().is_relative_to(ROOT):
        raise ValueError("Choose a new directory outside the checkout")
    data = subprocess.check_output(["git","-c","core.autocrlf=false","archive","--format=tar",ref,
                                    "--",*FILES],cwd=ROOT)
    files = {}
    with tarfile.open(fileobj=io.BytesIO(data),mode="r:") as arc:
        for item in arc:
            if item.isdir():
                continue
            name = item.name
            if (not item.isfile() or not (dest/name).resolve().is_relative_to(dest.resolve())
                    or name in files or not any(name==f or name.startswith(f+"/") for f in FILES)):
                raise ValueError("Unexpected archive entry")
            body = arc.extractfile(item).read().replace(b"\r\n",b"\n")
            if name in (CORE+"/model.py",CORE+"/statement_audit.py"):
                body = body.replace(b"\n",b"\r\n")
            files[name] = body
    registration = files[RUN+"/plan.json"]
    if sha(registration)!=PLAN:
        raise ValueError("Not the registered experiment")
    config = json.loads(registration)
    checks = {**config["code"],"experiments/dialogue_runner.py":config["runner"],
              "experiments/dialogue_score.py":config["scorer"],"benchmarks/social/scenarios.jsonl":config["data"]}
    for path, digest in checks.items():
        if sha(files[path])!=digest:
            raise ValueError("File does not match registration: "+path)
    graph = sorted((Path(k).name,sha(b)) for k,b in files.items() if k.startswith(CORE+"/") and k.endswith(".py"))
    if sha(json.dumps(graph).encode())!=config["graph"]:
        raise ValueError("Incorrect graph")
    dest.mkdir(parents=True)
    for name, body in files.items():
        path=dest/name
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as stream:
            stream.write(body)
        if sha(path.read_bytes())!=sha(body):
            raise ValueError("Output mismatch")
    print("Validated",len(files),"files",config["graph"],PLAN)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--ref",default=REV,help="Equivalent local research tree e9b7ab7 also supported")
    args=p.parse_args()
    export(args.out,args.ref)
