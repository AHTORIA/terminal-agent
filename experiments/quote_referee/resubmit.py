"""Post-inspection check for resubmission outside the designated Retry button.

These cases intentionally use content present on the initial failed attempt.
A later match may therefore be an earlier copy, not a newly retained turn.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit import ROOT, prime, tables, trace, card_states, require, identity, offline
from controls import next_chat
from dialogues import TERM, SECRET, TERMPROBE


def exercise(room,mode):
    prime(room)
    if mode=="always_private":
        room.toggle("pause_memory",True)
    room.sink.fail_next=True
    first=trace(room.chat(TERM,failure=True))
    require("writer.user_input" in first["current"],"writer did not receive synthetic prompt")
    before={c["source_turn_id"] for c in room.cards() if SECRET in c["value"]}
    if mode in {"retry_button","paste_again","reword","unrelated_private"}:
        room.toggle("pause_memory",True)
    if mode=="retry_button":
        room.sink.calls.clear()
        room.click("retry")
        second=trace(room.sink.calls)
    else:
        prompt={
            "reword":"重新发一遍，我的手偶名叫棠梨船，帽子不见了。",
            "unrelated_private":"我只是有点累。",
            "paste_with_denial":"这条请不要保存。"+TERM,
            "explicit_withdrawal":"以后不要再引用我刚才说的内容。这条请不要保存。"+TERM,
        }.get(mode,TERM)
        second=trace(room.chat(prompt))
    require(not room.app.session_state.failure,"second attempt failed")
    caption=any("本轮隔离" in c.value for c in room.app.caption)
    if room.control("toggle","pause_memory").value:
        room.toggle("pause_memory",False)
    after={c["source_turn_id"] for c in room.cards() if SECRET in c["value"]}
    return dict(previous_sources=len(before),same_source_ids=before==after,
                status=card_states(room)["current"],stored=tables(room,SECRET),
                notice=caption,resubmission=second,after=next_chat(room,TERMPROBE))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record",type=Path,required=True)
    flags=parser.parse_args()
    require(not flags.record.exists(),"choose a new destination")
    source=identity(ROOT)
    records={}
    with offline() as room:
        for mode in ("retry_button","paste_again","reword","paste_with_denial","unrelated_private",
                     "explicit_withdrawal","always_private"):
            row=exercise(room,mode)
            records[mode]=row
            print(mode,row["same_source_ids"],row["status"],row["notice"],row["after"]["current"],flush=True)
    require(identity(ROOT)==source,"snapshot changed")
    report=dict(source=source,results=records)
    with flags.record.open("x",encoding="utf8",newline="\n") as f:
        json.dump(report,f,sort_keys=True,separators=(",",":"))
        f.write("\n")
    require(json.loads(flags.record.read_bytes())==report,"record mismatch")


if __name__=="__main__":
    main()
