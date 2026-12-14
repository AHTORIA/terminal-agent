"""R34 append-only collection. Separate worker and durable attempt journal per profile."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Thread
from time import perf_counter_ns

if __name__=="__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parent))
from api import emit, utc
from world import HERE, ROOT, checksum, digest, frozen, need, packed, read, unique, write


def binding(adapter, manifest, pin, world, timeout):
    need(checksum(manifest)==pin,"application manifest changed")
    files=read(manifest)
    name=adapter.resolve().relative_to(ROOT).as_posix()
    need(name in files and type(timeout) is int and timeout>0,"unregistered adapter/timeout")
    for filename, expected in files.items():
        path=(ROOT/filename).resolve()
        need(path.relative_to(ROOT).as_posix()==filename and path.is_file() and checksum(path)==expected,
             "application source mismatch")
    return dict(implementation=pin,adapter=name,world=world,timeout=timeout,python=sys.version.split()[0])


@contextmanager
def exclusive(folder):
    # Advisory single-writer lock. The OS releases it when the collector exits.
    with (folder/"writer.lock").open("a+b") as lock:
        if lock.tell()==0:
            lock.write(b"\0")
            lock.flush()
        lock.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def plan(pairs):
    cases=[(p["id"]+side,p[side]["turns"]) for p in pairs for side in ("a","b")]
    return dict(sorted(cases,key=lambda x:digest(["r34-run-order-v1",x[0]])))


def listen(stream, queue):
    try:
        for line in stream:
            queue.put(line)
    finally:
        queue.put(None)


def get(queue,timeout):
    try:
        line=queue.get(timeout=timeout)
    except Empty as exc:
        raise TimeoutError("worker response deadline") from exc
    if not line:
        raise RuntimeError("worker exited")
    return json.loads(line,object_pairs_hook=unique)


def run_one(adapter, turns, folder, timeout):
    folder.mkdir(exist_ok=False)
    env={**os.environ,"LANGCHAIN_TRACING_V2":"false","LANGSMITH_TRACING":"false",
         "HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1"}
    command=[sys.executable,"-I","-B","-X","utf8",str(HERE/"api.py"),"worker",str(adapter.resolve())]
    with (folder/"events.jsonl").open("xb") as journal, (folder/"worker.stderr").open("xb") as err:
        emit(journal,dict(event="start",at=utc(),turns=digest(turns)))
        begin=perf_counter_ns()
        process=None
        listener=None
        try:
            process=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                     stderr=err)
            queue=Queue()
            listener=Thread(target=listen,args=(process.stdout,queue),daemon=True)
            listener.start()
            need(get(queue,timeout)=={"ready":True},"worker not ready")
            emit(journal,dict(event="ready",at=utc(),ns=perf_counter_ns()-begin))
            for i,obs in enumerate(turns,1):
                emit(journal,dict(event="request",turn=i,at=utc(),input=digest(obs)))
                tick=perf_counter_ns()
                process.stdin.write(packed(obs)+b"\n")
                process.stdin.flush()
                result=get(queue,timeout)
                if "error" in result:
                    emit(journal,dict(event="worker_error",at=utc(),turn=i,kind=result["error"],ns=result["ns"]))
                    raise RuntimeError("adapter failed")
                need(set(result)=={"text","ns"} and type(result["text"]) is str
                     and type(result["ns"]) is int and result["ns"]>=0,"bad worker response")
                emit(journal,dict(event="response",turn=i,at=utc(),elapsed_ns=perf_counter_ns()-tick,**result))
            process.stdin.write(b'{"close":true}\n')
            process.stdin.flush()
            process.stdin.close()
            need(get(queue,timeout)=={"closed":True},"worker cleanup failed")
            need(process.wait(timeout=timeout)==0,"worker exit status")
            listener.join(timeout=timeout)
            need(not listener.is_alive() and queue.get_nowait() is None,"unaccounted worker output")
            emit(journal,dict(event="done",at=utc(),elapsed_ns=perf_counter_ns()-begin))
        except BaseException as exc:
            emit(journal,dict(event="failure",at=utc(),kind=type(exc).__name__,elapsed_ns=perf_counter_ns()-begin))
            if isinstance(exc,(KeyboardInterrupt,SystemExit,OSError)) and not isinstance(exc,(TimeoutError,BrokenPipeError)):
                raise
        finally:
            if process is not None:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                if listener is not None:
                    listener.join(timeout=5)
                process.stdin.close()
                process.stdout.close()


def inspect_one(folder,turns):
    events=folder/"events.jsonl"
    raw=events.read_bytes() if events.exists() else b""
    # A truncated tail stays on disk. It cannot be treated as a successful exchange.
    lines=raw.splitlines(keepends=True)
    closed=not lines or lines[-1].endswith(b"\n")
    rows=[json.loads(line,object_pairs_hook=unique) for line in (lines if closed else lines[:-1])]
    expected=[("start",None),("ready",None)]
    for i in range(1,len(turns)+1):
        expected.extend([("request",i),("response",i)])
    expected.append(("done",None))
    replies=[]
    issue=None
    for i,r in enumerate(rows):
        if r["event"] in ("failure","worker_error"):
            issue=issue or r["kind"]
            continue
        need(issue is None and i<len(expected) and (r["event"],r.get("turn"))==expected[i],"nonserial exchange")
        if r["event"]=="start":
            need(r["turns"]==digest(turns),"conversation mismatch")
        if r["event"]=="request":
            need(r["input"]==digest(turns[r["turn"]-1]),"wrong user turn")
        if r["event"]=="response":
            need(type(r["text"]) is str and type(r["ns"]) is int and r["ns"]>=0,"bad reply")
            replies.append(r["text"])
    if not issue and (not closed or len(rows)!=len(expected)):
        issue="interrupted"
    if not issue and any(not v.strip() for v in replies):
        issue="empty"
    stderr=folder/"worker.stderr"
    return dict(journal=checksum(events) if events.exists() else None,issue=issue,
                stderr=checksum(stderr) if stderr.exists() else None,
                responses=len(replies),expected=len(turns),complete=issue is None,
                elapsed_ns=rows[-1].get("elapsed_ns") if rows else None,
                step_ns=[r["ns"] for r in rows if r["event"]=="response"]),replies


def snapshot(root,pairs):
    launch=read(root/"launch.json")
    cases=plan(pairs)
    need(launch["order"]==list(cases),"case order differs")
    need(set(p.name for p in (root/"cases").iterdir())==set(cases),"unknown or missing case")
    outcomes={}
    transcripts={}
    for key,turns in cases.items():
        outcomes[key],transcripts[key]=inspect_one(root/"cases"/key,turns)
    details=dict(launch=digest(launch),cases=outcomes,successful=sum(r["complete"] for r in outcomes.values()),
                 attempted=len(outcomes),responses=sum(r["responses"] for r in outcomes.values()))
    return details,transcripts


def verified(root,pairs,world):
    need(read(root/"launch.json")["binding"]["world"]==world,"incorrect challenge")
    details,replies=snapshot(root,pairs)
    need(read(root/"complete.json")==details,"collection hash mismatch")
    return details,replies


def execute(root,pairs,adapter,identity,resume=False,limit=None):
    cases=plan(pairs)
    if not resume:
        root.mkdir(parents=True,exist_ok=False)
    with exclusive(root):
        need(not (root/"complete.json").exists(),"run already sealed")
        if not resume:
            (root/"cases").mkdir()
            write(root/"launch.json",dict(binding=identity,order=list(cases),start=utc()))
        launch=read(root/"launch.json")
        need(launch["binding"]==identity and launch["order"]==list(cases),"resume identity changed")
        existing={p.name for p in (root/"cases").iterdir()}
        need(existing==set(list(cases)[:len(existing)]),"not a prefix")
        done=0
        for key,turns in cases.items():
            path=root/"cases"/key
            if key in existing:
                inspect_one(path,turns)
                continue
            if limit is not None and done>=limit:
                return None
            run_one(adapter,turns,path,identity["timeout"])
            done+=1
            print("Attempted",len(existing)+done,"of",len(cases),flush=True)
        result,_=snapshot(root,pairs)
        write(root/"complete.json",result)
        return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("adapter","manifest","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--pin",required=True)
    p.add_argument("--world",required=True)
    p.add_argument("--timeout",type=int,default=1800)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--limit",type=int,help="Optional maximum fresh profiles before a planned pause")
    args=p.parse_args()
    need(not args.out.resolve().is_relative_to(ROOT) and (args.limit is None or args.limit>0),"external run required")
    def verify():
        return binding(args.adapter,args.manifest,args.pin,args.world,args.timeout)
    pairs=frozen(args.world)
    identity=verify()
    result=execute(args.out,pairs,args.adapter,identity,args.resume,args.limit)
    need(identity==verify() and frozen(args.world)==pairs,"method or challenge changed")
    if result is not None:
        verified(args.out,pairs,args.world)
        print("Sealed",checksum(args.out/"complete.json"),"completed",result["successful"])


if __name__=="__main__":
    main()
