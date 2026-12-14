"""Check the clear confirmation, stale tabs and the post-clear model boundary."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import strict as suite
import controls
from replay import COMMIT, SOURCE, check, digest, identity, old, PROBES
from dialogues import SEED, TERM, SECRET, OLD
from controls import second_tab


def wipe(room,mode,route):
    result={"creation":suite.activate(room,"auto_single" if mode=="automatic" else "single")}
    manual=mode=="manual"
    if manual:
        suite.grant(room)
    first=suite.send(room,SEED)
    check(first["status"]["old"]==["history"],"no positive old source")
    stale=second_tab(room)
    if manual:
        suite.grant(stale)
    result["old_tab_before"]=suite.view(stale)
    room.toggle("inspect_",True)
    result["sidebar_after_clear_notice"]=any("清空后" in w.value and "单独勾选" in w.value
                                              for w in room.app.sidebar.caption)
    room.toggle("confirm_clear_",True,checkbox=True)
    room.sink.calls.clear()
    room.click("clear_memory")
    check(not room.sink.calls,"clear called model")
    result["after_clear"]=suite.view(room)
    result["old_in_tables"]=suite.tables(room,OLD)
    if route=="send":
        result["stale_action"]=suite.send(stale,TERM)
    else:
        stale.app.run()
        stale.check()
        result["stale_action"]=suite.send(stale,suite.CHANGE)
    result["next_try"]=suite.send(stale,TERM)
    result["new_tab"]=suite.send(second_tab(room),"排练时又碰上意外情况，先聊聊这件事。")
    if suite.checked(room) is False:
        suite.grant(room)
        result["approved_after"]=suite.send(room,"我的手偶打算去参加木偶戏排练，准备得怎么样了？")
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--content",default=SOURCE)
    parser.add_argument("--tag",default=COMMIT[:7])
    args=parser.parse_args()
    old()
    check(args.tag.isalnum(),"simple tag required")
    source=args.source.resolve()
    check(identity(source)==args.content,"wrong source")
    out=args.out.resolve()
    work=args.work.resolve()
    check(not work.is_relative_to(PROBES) and not out.is_relative_to(PROBES),"prior suite must remain read-only")
    out.mkdir(parents=True,exist_ok=True)
    name=out/(args.tag+"-wipe.json")
    check(not name.exists(),"choose a new output")
    probe=suite.local_probe
    if str(probe.ROOT) in sys.path:
        sys.path.remove(str(probe.ROOT))
    probe.HERE=work
    controls.ROOT=probe.ROOT=source
    probe.APP=source/"app.py"
    sys.path.insert(0,str(source))
    records={}
    with probe.offline() as room:
        check(Path(room.book.__file__).resolve().is_relative_to(source),"loaded non-snapshot core")
        for mode in ("manual","automatic"):
            for route in ("send","refresh"):
                key=mode+"_"+route
                row=records[key]=wipe(room,mode,route)
                print(key,"notice",row["sidebar_after_clear_notice"],"manual",row["after_clear"]["manual"],
                      "stale input submitted",row["stale_action"]["delivery"]["roles"],
                      "stored",row["next_try"]["tables"],"next",row["new_tab"]["delivery"]["current"])
    check(identity(source)==args.content,"changed source")
    old()
    report=dict(source=args.content,results=records)
    with name.open("x",encoding="utf8",newline="\n") as f:
        json.dump(report,f,sort_keys=True,separators=(",",":"))
        f.write("\n")
    check(json.loads(name.read_bytes())==report,"output changed")
    print(digest(name))


if __name__=="__main__":
    main()
