"""Isolated R32 worker runner. Receipt per turn, retained on subprocess death."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from queue import Queue, Empty
import subprocess
import sys
from threading import Thread
from time import perf_counter_ns, time_ns

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from benchmarks.rescope.scoring import digest, dumps, score
from benchmarks.rescope.worker import INPUT, validate


def now():
    return datetime.now(timezone.utc).isoformat()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def save(path, data):
    raw = dumps(data)+b"\n"
    temp = path.with_name(path.name+".partial-"+str(time_ns()))
    with temp.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    require(not path.exists(), "A receipt already exists")
    temp.rename(path)


def read(path):
    return json.loads(path.read_bytes())


def checksum(path):
    return sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


class Pipe:
    def __init__(self,adapter,stderr,timeout):
        self.stderr = stderr.name
        self.timeout = timeout
        opts = {"creationflags":subprocess.CREATE_NO_WINDOW} if os.name=="nt" else {}
        with stderr.open("xb") as diag:
            self.p = subprocess.Popen([sys.executable,"-I","-B","-X","utf8",str(HERE/"worker.py"),str(adapter)],
                                      cwd=ROOT,stdin=subprocess.PIPE, stdout=subprocess.PIPE,stderr=diag, **opts)
        self.lines = Queue()
        def collect():
            try:
                for raw in self.p.stdout:
                    self.lines.put(raw)
            finally:
                self.lines.put(None)
        self.reader = Thread(target=collect, daemon=True)
        self.reader.start()

    def request(self,message):
        self.p.stdin.write(dumps(message)+b"\n")
        self.p.stdin.flush()
        try:
            raw=self.lines.get(timeout=self.timeout)
        except Empty:
            raise TimeoutError("Worker timeout") from None
        if raw is None:
            raise EOFError("Worker exited")
        return json.loads(raw)

    def stop(self):
        try:
            self.p.stdin.close()
        except OSError:
            pass
        try:
            self.p.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait(timeout=5)
        self.reader.join(timeout=1)
        if not self.reader.is_alive():
            self.p.stdout.close()
        return self.p.returncode


def restore(folder, case):
    turns=case["turns"]
    rows=[]
    for j,t in enumerate(turns):
        path=folder/f"{j:02d}.json"
        if not path.exists():
            break
        row=read(path)
        require(row["index"]==j and row["input"]==digest({k:t[k] for k in INPUT}),"Turn identity mismatch")
        if row["status"]=="ok":
            validate(row["prediction"])
        rows.append(row)
    require(len(rows)==len(list(folder.glob("[0-9][0-9].json"))),"Receipt gap")
    head=read(folder/"start.json")
    require(head["id"]==case["id"] and head["case"]==digest(case),"Case identity mismatch")
    return rows


def finish(folder,case,error):
    rows=restore(folder,case)
    for j in range(len(rows),len(case["turns"])):
        x={k:case["turns"][j][k] for k in INPUT}
        row=dict(index=j,input=digest(x),status="skipped",prediction=None)
        save(folder/f"{j:02d}.json",row)
        rows.append(row)
    save(folder/"done.json",dict(id=case["id"],error=error,hash=digest(rows),completed=now()))


def load_case(folder, case):
    row=read(folder/"done.json")
    turns=restore(folder,case)
    error=read(folder/"error.json") if (folder/"error.json").is_file() else None
    require(row["error"]==error,"Worker error receipt mismatch")
    require(row["id"]==case["id"] and row["hash"]==digest(turns) and
            len(turns)==len(case["turns"]), "Incomplete or changed case")
    return dict(**row,turns=turns)


def collect(cases,adapter,out,timeout):
    pipe=None
    try:
        for index,case in enumerate(cases):
            folder=out/f"{index:04d}"
            folder.mkdir(exist_ok=True)
            if (folder/"done.json").is_file():
                load_case(folder,case)
                continue
            if (folder/"start.json").exists():
                # Interrupted parent. Keep acknowledged steps. No repeat of a
                # potentially acted-on prompt, even for a missing first receipt.
                error=read(folder/"error.json") if (folder/"error.json").exists() else dict(
                    phase="parent_interrupted",kind="unfinished_case")
                if not (folder/"error.json").exists():
                    save(folder/"error.json",error)
                finish(folder,case,error)
                continue
            stderr=out/(pipe.stderr if pipe else f"worker-{index:04d}.stderr.log")
            save(folder/"start.json",dict(id=case["id"],case=digest(case),time=now(),stderr=stderr.name))
            phase="open"
            j=None
            error=None
            try:
                if pipe is None:
                    pipe=Pipe(adapter,stderr,timeout)
                require(pipe.request({"open":True})=={"ready":True},"Bad worker handshake")
                for j,t in enumerate(case["turns"]):
                    phase="turn"
                    x={k:t[k] for k in INPUT}
                    start=perf_counter_ns()
                    pred=validate(pipe.request(x))
                    elapsed=perf_counter_ns()-start
                    phase="storage"
                    save(folder/f"{j:02d}.json",dict(index=j,input=digest(x),status="ok",
                                                  prediction=pred,ns=elapsed))
                phase="close"
                require(pipe.request({"close":True})=={"closed":True},"Bad close acknowledgement")
            except Exception as e:
                if phase=="storage":
                    raise
                code=pipe.stop() if pipe is not None else None
                pipe=None
                error=dict(phase=phase,index=j if phase=="turn" else None,kind=type(e).__name__,
                           exit_code=code,stderr=stderr.name,time=now())
                save(folder/"error.json",error)
                if phase=="turn":
                    save(folder/f"{j:02d}.json",dict(index=j,input=digest(x),status="failed",prediction=None))
            finish(folder,case,error)
            if (index+1)%8==0 or error:
                print("saved",index+1,"/",len(cases),"fault" if error else "",flush=True)
    finally:
        if pipe is not None:
            pipe.stop()


def finalize(cases,out,write):
    receipts=[load_case(out/f"{i:04d}",c) for i,c in enumerate(cases)]
    summary=dict(header=read(out/"header.json"),receipts_sha256=digest(receipts),**score(cases,receipts))
    path=out/"summary.json"
    if write:
        save(path,summary)
    require(read(path)==summary,"Result mismatch")
    return checksum(path)


def manifest():
    paths=["worker.py","scoring.py","run.py","cases.json","PROTOCOL.md"]
    return {name:checksum(HERE/name) for name in paths}


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("command",choices=("launch","resume","verify"))
    cli.add_argument("--adapter",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--timeout",type=float,default=120)
    cli.add_argument("--registered",action="store_true")
    cli.add_argument("--freeze",required=True)
    args=cli.parse_args()
    if not args.registered or not args.adapter.is_absolute() or not 0<args.timeout or not isfinite(args.timeout):
        cli.error("Use a preregistered absolute adapter path and finite timeout")
    if not sys.flags.isolated or not sys.dont_write_bytecode or not sys.flags.utf8_mode:
        cli.error("Run with -I -B -X utf8")
    files=manifest()
    require(digest(files)==args.freeze,"Frozen scoring or corpus changed")
    adapter=args.adapter.resolve(strict=True)
    settings=dict(files=files,adapter=checksum(adapter),timeout=args.timeout,python=sys.version)
    cases=read(HERE/"cases.json")
    out=args.out.resolve()
    header=out/"header.json"
    if args.command=="launch":
        out.mkdir(parents=True,exist_ok=False)
        save(header,dict(settings=settings,started=now()))
    require(read(header)["settings"]==settings,"Settings changed")
    if args.command!="verify":
        require(not (out/"summary.json").exists(),"Results already committed")
        collect(cases,adapter,out,args.timeout)
        require(manifest()==files and checksum(adapter)==settings["adapter"],"Source changed during run")
    print("verified",finalize(cases,out,args.command!="verify"))


if __name__=="__main__":
    main()
