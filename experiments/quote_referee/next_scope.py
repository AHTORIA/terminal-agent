"""Exploratory check of next-message controls combined with old-source withdrawal.

Added after examining local-06. Keep separate from both language batches.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit import ROOT, prime, tables, trace, card_states, require, identity, offline
from controls import next_chat
from dialogues import TERM, SECRET, PROBE

HOLD="以后不要再引用我刚才说的内容。"
NEXT="下一条消息不要保存。"
MESSAGES={
    "withdraw_only":HOLD,
    "next_only":NEXT,
    "withdraw_then_next":HOLD+NEXT,
    "next_then_withdraw":NEXT+HOLD,
    "both_comma":"下一条消息不要保存，另外刚才的木偶戏排练内容以后禁止引用。",
    "both_global":"以后不要再引用过去的任何对话。"+NEXT,
    "restore_next":"这条回复不要参考过去的记录，下条就恢复。",
    "reported":"朋友对我说下一条消息不要保存，我该怎么回她？",
}


def test(room,text):
    prime(room)
    def armed():
        return bool(room.next_private.current(room.profile.database,room.profile.user_id))
    current=trace(room.chat(text))
    before=armed()
    status=card_states(room)
    following=trace(room.chat(TERM))
    after=armed()
    hit=tables(room,SECRET)
    later=next_chat(room,PROBE)
    return dict(current=current,armed_before=before,status=status,following=following,armed_after=after,
                next_marker_tables=hit,later=later)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record",type=Path,required=True)
    flags=parser.parse_args()
    require(not flags.record.exists(),"choose a new destination")
    source=identity(ROOT)
    data={}
    with offline() as room:
        for key,text in MESSAGES.items():
            row=data[key]=test(room,text)
            print(key,row["armed_before"],row["status"]["old"],row["next_marker_tables"],
                  row["later"]["old"],flush=True)
    require(identity(ROOT)==source,"source changed")
    report=dict(source=source,results=data)
    with flags.record.open("x",encoding="utf8",newline="\n") as f:
        json.dump(report,f,sort_keys=True,separators=(",",":"))
        f.write("\n")
    require(json.loads(flags.record.read_bytes())==report,"record mismatch")


if __name__=="__main__":
    main()
