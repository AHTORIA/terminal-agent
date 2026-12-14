"""Inspect the failed turn itself, not only the older sources consulted by it."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit import FROZEN, ROOT, tables, prime, trace, card_states, require, identity, offline
from controls import action, by_label, next_chat
from dialogues import TERM, SECRET, TERMPROBE


def switch_after_failure(room,condition):
    prime(room)
    if condition=="private_from_start":
        room.toggle("pause_memory",True)
    room.sink.fail_next=True
    first=trace(room.chat(TERM,failure=True))
    require("writer.user_input" in first["current"],"need an actual failed draft")
    existing=tables(room,SECRET)
    tested={}
    if condition=="user_pauses_then_retries":
        room.toggle("pause_memory",True)
    if condition=="forget_failed_source":
        action(room,"forget_",SECRET)
    if condition=="hold_failed_source":
        action(room,"pause_one_",SECRET)
    room.sink.calls.clear()
    retried=False
    if condition=="new_chat_instead":
        room.click("new_chat")
    elif condition=="replacement_message":
        room.chat("刚才我说错了，刚才那个名作废。")
    elif condition=="request_private_replacement":
        room.chat("上一条不要保留。刚才发错了。")
    elif any(w.key=="retry" and not w.disabled for w in room.app.button):
        room.click("retry")
        retried=True
    retry=trace(room.sink.calls)
    isolation=any("本轮隔离" in w.value for w in room.app.caption)
    notices=sorted(set(t for w in [*room.app.caption,*room.app.warning,*room.app.info]
                       for t in ("隔离","重试","已保存","已记录","旧请求","暂停","确认") if t in w.value))
    if room.control("toggle","pause_memory").value:
        room.toggle("pause_memory",False)
    state=card_states(room)["current"]
    stored=tables(room,SECRET)
    later=next_chat(room,TERMPROBE)
    return dict(first=first,at_failure=existing,retried=retried,retry_or_change=retry,
                notice_tags=notices,isolated_banner=isolation,status=state,stored=stored,
                next_chat=later)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record",type=Path)
    parser.add_argument("--alternate",action="store_true")
    flags=parser.parse_args()
    source=identity(ROOT)
    require(source==FROZEN or flags.alternate,"wrong source")
    if flags.record:
        require(not flags.record.exists(),"choose fresh output")
    cases={}
    with offline() as room:
        for case in ("ordinary","private_from_start","user_pauses_then_retries","new_chat_instead",
                     "forget_failed_source","hold_failed_source","replacement_message","request_private_replacement"):
            item=switch_after_failure(room,case)
            cases[case]=item
            print(case,item["at_failure"],item["retried"],item["isolated_banner"],item["status"],
                  item["next_chat"]["current"],flush=True)
    if flags.record:
        report=dict(source=source,results=cases)
        with flags.record.open("x",encoding="utf-8",newline="\n") as f:
            json.dump(report,f,ensure_ascii=False,sort_keys=True,separators=(",",":"))
            f.write("\n")
        require(json.loads(flags.record.read_bytes())==report,"round trip mismatch")


if __name__=="__main__":
    main()
