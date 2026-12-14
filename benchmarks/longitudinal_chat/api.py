"""R34 public adapter contract, development collection and label-free worker."""
from __future__ import annotations

from contextlib import redirect_stdout
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent


def dev():
    """Four authored development pairs, including their semantic rubrics."""
    return json.loads((HERE/"dev.json").read_bytes())


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def emit(stream, event):
    stream.write((json.dumps(event,ensure_ascii=False,sort_keys=True)+"\n").encode())
    stream.flush()
    os.fsync(stream.fileno())


def answer(agent, turn):
    # Forward three immutable primitives. No ID, position, rubric or future text.
    reply = agent.step(text=turn["text"], now=turn["now"], new_session=turn["new_session"])
    if type(reply) is not str:
        raise TypeError("step must return the final visible string")
    return reply


def run_dev(factory, out):
    """Development only. 'out' must be a fresh JSONL file. No automatic retries."""
    with Path(out).open("xb") as stream:
        for pair in dev():
            for side in ("a","b"):
                agent = factory()
                try:
                    for i,turn in enumerate(pair[side]["turns"],1):
                        key = dict(pair=pair["id"],side=side,turn=i)
                        emit(stream,dict(key,event="request",at=utc(),observation=turn))
                        start = perf_counter_ns()
                        try:
                            reply = answer(agent,turn)
                        except BaseException as exc:
                            emit(stream,dict(key,event="error",at=utc(),error=type(exc).__name__,
                                             ns=perf_counter_ns()-start))
                            raise
                        emit(stream,dict(key,event="response",at=utc(),text=reply,ns=perf_counter_ns()-start))
                finally:
                    if hasattr(agent,"close"):
                        agent.close()
    return Path(out)


def _load(path):
    adapter=Path(path).resolve()
    sys.path[:0]=[str(adapter.parent),str(HERE.parents[1])]
    spec=importlib.util.spec_from_file_location("r34_application",adapter)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module.factory()


def _worker(path):
    """Single trajectory. Keep ordinary print logs on stderr and reserve stdout for JSON."""
    wire=sys.stdout.buffer
    def send(**msg):
        wire.write(json.dumps(msg,ensure_ascii=True).encode()+b"\n")
        wire.flush()
    with redirect_stdout(sys.stderr):
        agent=_load(path)
        try:
            send(ready=True)
            for line in sys.stdin.buffer:
                obs=json.loads(line)
                if obs=={"close":True}:
                    break
                if set(obs)!={"text","now","new_session"}:
                    raise ValueError("unexpected observation")
                start=perf_counter_ns()
                try:
                    text=answer(agent,obs)
                except Exception as exc:
                    send(error=type(exc).__name__,ns=perf_counter_ns()-start)
                    raise
                send(text=text,ns=perf_counter_ns()-start)
            else:
                raise RuntimeError("incomplete conversation")
        finally:
            if hasattr(agent,"close"):
                agent.close()
        send(closed=True)


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="worker":
        _worker(sys.argv[2])
    else:
        print(json.dumps(dev(),ensure_ascii=False,indent=2))
