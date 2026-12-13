"""Commit R32 adapters, core dependencies, baseline, endpoints and opaque test hashes."""
from pathlib import Path
from hashlib import sha256
import argparse
import importlib.metadata
import json
import platform
import os
import subprocess
from io import BytesIO
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[2]
BASE="cd51f9c1492e772e68931b5e0e912948c147551b"
CHALLENGE="6cdc97d21f09903cd4c555d095730288df2b39136db0ce7ee1b52cfc8b5fcffc"
ADAPTERS={
    "candidate":"standing_eval/candidate",
    "prior":"rescope_eval/prior",
    "replay":"standing_legacy/replay",
    "challenger":"rescope_control/challenger",
    "no_suffix":"rescope_eval/no_suffix",
    "no_reference":"rescope_eval/no_reference",
    "no_undo":"rescope_eval/no_undo",
    "one_timer":"standing_eval/one_timer",
    "no_deadlines":"standing_eval/no_deadlines",
}
CORE="examples/emotional-companion/core"
PIN=Path(__file__).with_name("registration.json")


def norm(b):
    return sha256(b.replace(b"\r\n",b"\n")).hexdigest()


def encode(x):
    return json.dumps(x,sort_keys=True,separators=(",",":")).encode("ascii")


def digests(paths,root):
    return {p.relative_to(root).as_posix():norm(p.read_bytes()) for p in paths}


def export_prior(dst):
    dst.mkdir(exist_ok=False,parents=True)
    pack=subprocess.check_output(
        ["git","archive","--format=zip",BASE,"--",CORE,"experiments/standing_eval/candidate.py"],
        cwd=ROOT,env={**os.environ,"GIT_NO_LAZY_FETCH":"1","GIT_ALLOW_PROTOCOL":"file"})
    with ZipFile(BytesIO(pack)) as z:
        for name in z.namelist():
            if name.endswith(".py") and (dst/name).resolve().is_relative_to(dst.resolve()):
                z.extract(name,dst)


def identity(home):
    panel=digests([ROOT/"benchmarks"/"rescope"/p for p in
                   ("worker.py","scoring.py","run.py","cases.json","PROTOCOL.md")],
                   ROOT/"benchmarks/rescope")
    if sha256(encode(panel)).hexdigest()!=CHALLENGE:
        raise ValueError("independent protocol changed")
    runtime=[*sorted((ROOT/CORE).glob("*.py")),ROOT/"research/PRE_RELEASE_R32.md",
             ROOT/"research/R32_CONTROL.md",Path(__file__),Path(__file__).with_name("preflight.py"),
             *(ROOT/"experiments"/(f+".py") for f in ADAPTERS.values())]
    old=digests([*sorted((home/CORE).glob("*.py")),home/"experiments/standing_eval/candidate.py"],home)
    if not old or len(old)<30:
        raise ValueError("export missing")
    return dict(previous=BASE,prior=old,adapters=ADAPTERS,files=digests(runtime,ROOT),
                challenge=CHALLENGE,test_files=panel,python=platform.python_version(),
                versions={k:importlib.metadata.version(k) for k in
                          ("langchain-core","langgraph","pydantic","openai","langchain-openai")})


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--prior-home",type=Path,required=True)
    cli.add_argument("--export",action="store_true")
    cli.add_argument("--prepare",action="store_true")
    opts=cli.parse_args()
    home=opts.prior_home.resolve()
    if opts.export:
        export_prior(home)
    record=identity(home)
    if opts.prepare:
        with PIN.open("xb") as f:
            f.write(encode(record)+b"\n")
    if json.loads(PIN.read_bytes())!=record:
        raise ValueError("recover the pinned product, interpreter and adapters first")
    print(sha256(encode(record)).hexdigest())


if __name__=="__main__":
    main()
