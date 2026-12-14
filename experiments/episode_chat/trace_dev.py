"""Developer-only, public synthetic diagnostic. Never run against real profiles.

The application and the sealed evaluator do not import this file. Record the
visible draft and user-facing revision request, never a provider chain of thought.
"""
import argparse
from contextlib import redirect_stderr
import json
from pathlib import Path
import os
import sys
from time import monotonic
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import study
from benchmarks.longitudinal_chat import api


def main():
    parser = argparse.ArgumentParser()
    for k in ("smp","q4","server","encoder","root"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--model",choices=study.MODELS,required=True)
    parser.add_argument("--arm",choices=study.ARMS,default="forest")
    parser.add_argument("--cpu",action="store_true")
    parser.add_argument("--pairs",nargs="+",default=["D01"])
    parser.add_argument("--sides",nargs="+",default=["a","b"])
    args = parser.parse_args()
    pairs = api.dev()
    study.require(set(args.pairs)<={x["id"] for x in pairs} and set(args.sides)<={"a","b"},"Development only")
    root = args.root.resolve()
    study.require(not root.exists() and study.ROOT not in root.parents,"Need a fresh external path")
    study.assets(args,[args.model])
    root.mkdir(parents=True)
    study.new(root/"software.json",{p.name:study.digest(study.lf(p)) for p in
                                  (study.ROOT/"examples/emotional-companion/core").glob("*.py")})
    with study.service(args) as (env,backend), patch.dict(os.environ,env,clear=True), (
            root/"trace.jsonl").open("xb") as log, (root/"meter.log").open("x",encoding="utf8") as errors, (
            redirect_stderr(errors)):
        import runtime
        original = runtime.graph.build_graph

        class Trace:
            def __init__(self):
                self.base=original()
            def stream(self, *a, **kw):
                for event in self.base.stream(*a,**kw):
                    for op,values in event.items():
                        if op=="executor":
                            api.emit(log,dict(event="draft",text=values["draft_response"]))
                        if op=="critic":
                            item = values["critic_feedback"]
                            api.emit(log,dict(event="assessment",approved=item.approved,comments=item.comments[:125],
                                              score=item.score,facts=item.Fact_Accuracy))
                    yield event

        with patch.object(runtime.graph,"build_graph",Trace):
            for pair in pairs:
                if pair["id"] not in args.pairs:
                    continue
                for side in args.sides:
                    app = runtime.Application(arm=args.arm)
                    try:
                        for i,entry in enumerate(pair[side]["turns"]):
                            start = monotonic()
                            api.emit(log,dict(event="public",pair=pair["id"],side=side,index=i,text=entry["text"]))
                            answer = api.answer(app,entry)
                            api.emit(log,dict(event="reply",text=answer,seconds=monotonic()-start))
                            print(pair["id"],side,i,round(monotonic()-start,2),bool(answer),flush=True)
                    finally:
                        app.close()


if __name__=="__main__":
    main()
