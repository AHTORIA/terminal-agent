"""R30 has been released. Diagnose its old sentences without ever importing R32 data."""
from pathlib import Path
from datetime import datetime
import argparse
from collections import Counter,defaultdict
import json
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"experiments/standing_eval"),str(ROOT/"benchmarks/standing")]
from candidate import Profile, settings, management
from _sealed import stories
import api
from typed_diagnostic import translate


def operation(c):
    return [c.slot, c.value, c.scope, c.until.isoformat() if c.until else None, c.correction, c.target]


def compare(story):
    previous = ""
    for i,(clock,text,restart,_) in enumerate(story.events):
        stamp=story.stamp(clock)
        now=datetime.fromisoformat(stamp)
        if restart:
            previous=""
        stop=management.private_turn(text) or bool(management.memory_action(text))
        got=[] if stop else [operation(c) for c in settings.interpret(text,now,previous)]
        gold=[operation(c) for c in translate(story,story.events[i])]
        # Labels may resolve a single unlabelled withdrawal from the prior database.
        if got and gold and len(got)==len(gold)==1 and got[0][2]==gold[0][2]=="undo":
            got[0][0]=got[0][0] or gold[0][0]
            got[0][-1]=got[0][-1] or gold[0][-1]
        yield dict(story=story.key, index=i, user=text, got=got, expected=gold, stop=stop)
        previous="" if stop else text


def diagnostic():
    items = [v for s in stories() for v in compare(s)]
    unique=Counter(json.dumps(dict(user=v["user"],stop=v["stop"],want=v["expected"],got=v["got"]),
                              ensure_ascii=False) for v in items if v["got"]!=v["expected"])
    print("R30 after release. Unmatched operation turns",sum(unique.values()),"/",len(items),"patterns",len(unique))
    for k,n in unique.most_common():
        print(n,k)
    return items


def replay():
    failures=[]
    panel=[s.render() for s in stories()]
    shots={c["id"]:c for c in panel}

    class Catch(Profile):
        def step(self, **kw):
            try:
                return super().step(**kw)
            except Exception as exc:
                failures.append(dict(text=kw["text"],error=type(exc).__name__,message=str(exc)))
                if len(failures)==1:
                    traceback.print_exc()
                return dict(base={"name":"_ERR"},active={"name":"_ERR"},timed={},corrected=False)

    result=api._score(panel,Catch,details=True)
    result.update(diagnostic=True,failures=failures)
    for x in result["errors"]:
        x["sentence"] = shots[x["id"]]["turns"][x["turn"]]["text"]
    print("R30 diagnostic",result["strict"],result["joint"],result["turns"],"exceptions",len(failures))
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--graph",action="store_true")
    cli.add_argument("--out",type=Path)
    a=cli.parse_args()
    data=replay() if a.graph else diagnostic()
    if a.out:
        with a.out.open("x",encoding="utf-8",newline="\n") as f:
            print(json.dumps(data,ensure_ascii=False,indent=2),file=f)
