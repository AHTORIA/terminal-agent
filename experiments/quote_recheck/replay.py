"""Replay six known suites on an isolated app export. Never modifies prior records."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
PROBES=HERE.parent/"quote_referee"
sys.path.insert(0,str(PROBES))
from snapshot import identity

COMMIT="a0f4b7dd53c84ec36484e2dff97f730723d21283"
SOURCE="b6497874dcf7b1b275374dafe3b8011f601a9a43be257b1179872f925592f60c"
BASE="7a149c1da23b03021d667ac47bf1726a7669fd672e02b37e269ce4cab5c18e3c"
ADDITIONS={
    "next_scope.py":"1e0c3325a90b4d95d7966b17a8b9ee3900deb97a0d345a8b4c6a95949b97374a",
    "d295802-next.json":"b4f331277b918cb1697bae6510bfafe4acd6cc56d21c5958ee5c74bfb280eafa",
    "9a249bc-next.json":"f6e40262c31e65b4a5cd84bb11a34688b442089423e905829f1ea26793d779a9",
}
SUITES={"next_scope":"-next","resubmit":"-resubmit","retry_probe":"-retries","controls":"-controls",
        "run_variants":"-variants","audit":""}


def check(condition,message):
    if not condition:
        raise AssertionError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def old():
    index=PROBES/"records.json"
    check(digest(index)==BASE,"prior manifest changed")
    expected=json.loads(index.read_bytes())["lf_sha256"]|ADDITIONS
    for name,h in expected.items():
        check(digest(PROBES/name)==h,"prior input changed "+name)
    return expected


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--suite",action="append",choices=SUITES)
    parser.add_argument("--content",default=SOURCE)
    parser.add_argument("--tag",default=COMMIT[:7])
    args=parser.parse_args()
    expected=old()
    source=args.source.resolve()
    check(identity(source)==args.content,"unexpected application snapshot")
    check(args.tag.isalnum(),"simple record name required")
    out=args.out.resolve()
    work=args.work.resolve()
    check(not out.is_relative_to(PROBES) and not work.is_relative_to(PROBES),"preserve prior probe folder")
    suites=args.suite or list(SUITES)
    files={k:out/(args.tag+SUITES[k]+".json") for k in suites}
    check(len(files)==len(suites) and not any(f.exists() for f in files.values()),"choose unused record names")
    out.mkdir(exist_ok=True,parents=True)
    env=dict(os.environ,QUOTE_AUDIT_SOURCE=str(source),OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
             OPENBLAS_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="")
    with TemporaryDirectory(dir=work,prefix="quote-recheck-") as td:
        tmp=Path(td)
        for name,pin in expected.items():
            if name.endswith(".py"):
                (tmp/name).write_bytes((PROBES/name).read_bytes())
                check(digest(tmp/name)==pin,"changed copy "+name)
        for name,target in files.items():
            print("running",name,flush=True)
            command=[sys.executable,"-I","-B","-X","utf8","-u",str(tmp/(name+".py")),"--record",str(target)]
            if name not in {"resubmit","next_scope"}:
                command.append("--alternate")
            subprocess.run(command,env=env,check=True,cwd=tmp)
            check(identity(source)==args.content==json.loads(target.read_bytes())["source"],"wrong snapshot")
            print(target.name,digest(target),flush=True)
    old()


if __name__=="__main__":
    main()
