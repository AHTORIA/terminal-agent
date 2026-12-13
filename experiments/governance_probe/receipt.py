"""Verify all frozen protective controls and each recovered gap using temporary profiles."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def read(name):
    return json.loads((HERE/name).read_bytes())


def run(name):
    result=subprocess.run([sys.executable,"-I","-B","-X","utf8",str(HERE/name),"--require-fixed"],
                          stdout=subprocess.PIPE,stderr=subprocess.PIPE,cwd=ROOT)
    if result.returncode:
        raise RuntimeError("Run "+name+" --require-fixed separately for safe diagnostics")
    return json.loads(result.stdout)


def check():
    a=run("probe.py")
    b=run("ui_replay.py")
    base=read("baseline.json")
    old=read("ui_baseline.json")
    if a["source_sha256"]!=b["source_sha256"] or a["python"]!=b["python"]:
        raise ValueError("Changed code or environment between runs")
    for pre,post in zip(base["cases"],a["cases"],strict=True):
        if pre["case"]!=post["case"]:
            raise ValueError("Changed scenario")
        if pre["status"]=="gap":
            if post["status"]!="resolved":
                raise ValueError("Did not resolve "+post["case"])
        elif pre!=post:
            raise ValueError("Protective control changed "+post["case"])
    if old["controls"]!=b["controls"]:
        raise ValueError("Missing UI controls")
    for pre,post in zip(old["observations"],b["observations"],strict=True):
        if (pre["interruption"]!=post["interruption"] or post["retry_writer_called"]
                or not post["newer_preserved"] or post["old_current_at_writer"] or post["old_replaced_new"]):
            raise ValueError("A stale attempt was replayed")
    files={**a["source_sha256"]}
    for path in (ROOT/"examples/emotional-companion/core/support_slots.py",
                 HERE/"probe.py",HERE/"ui_replay.py",HERE/"baseline.json",HERE/"ui_baseline.json"):
        files[path.relative_to(ROOT).as_posix()]=sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    return dict(python=a["python"],source_sha256=files,cases=a["cases"],
                controls=b["controls"],observations=b["observations"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive",action="store_true")
    cli.add_argument("--exact",action="store_true",help="Check the original repaired source hashes too.")
    opts=cli.parse_args()
    measured=check()
    if opts.archive:
        with (HERE/"repaired.json").open("x",encoding="utf8",newline="\n") as h:
            h.write(json.dumps(measured,indent=2,sort_keys=True)+"\n")
    prior=read("repaired.json")
    if not opts.exact:
        for row in (prior,measured):
            row.pop("source_sha256")
            row.pop("python")
    if measured!=prior:
        raise ValueError("Repaired observations changed")
    print("Verified",len(measured["cases"]),"core/web probes,",measured["controls"],
          "UI/storage controls and",len(measured["observations"]),"two-page retry scenarios")
