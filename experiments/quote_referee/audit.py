"""AppTest recording of synthetic source IDs, not model style or factual quality."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from local_probe import ROOT, HERE, offline, require
from dialogues import CASES, OLD, OTHER, FRESH, SECRET, SEED, SIDE, PROBE, SECOND, TERMPROBE
from snapshot import identity

FROZEN="397fc22ddef5a9979763c82e162865426c4f57c073a370e50bc6ea28c075a561"
WORDS={"old":OLD,"side":OTHER,"current":SECRET,"updated":FRESH}


def channels(calls,needle):
    return sorted({role+"."+field for role,data in calls for field,value in data.items()
                   if needle in str(value)})


def trace(calls):
    return dict(roles=[k for k,_ in calls],**{k:channels(calls,v) for k,v in WORDS.items()})


def card_states(room):
    cards=room.cards()
    return {k:sorted(c["status"] for c in cards if marker in c["value"]) for k,marker in WORDS.items()}


def tables(room,marker):
    # Presence after decryption only. No file names, keys, raw rows or
    # recovery codes are emitted or retained. Uses a disposable profile.
    found=[]
    with closing(room.profile.database.connect()) as db:
        names=[t[0] for t in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        for name in names:
            require(name.replace("_","").isalnum(),"unexpected table")
            for row in db.execute('SELECT * FROM "' + name + '"'):
                if any(marker in str(cell) or json.dumps(marker,ensure_ascii=True)[1:-1] in str(cell)
                       or (type(cell) is bytes and marker.encode() in cell) for cell in row):
                    found.append(name)
                    break
    return sorted(found)


def prime(room):
    room.activate()
    room.chat(SIDE)
    room.chat(SEED)
    before=card_states(room)
    require(before["old"]==before["side"]==["history"],"seed did not reach the active episode store")


def record(room,item):
    prime(room)
    calls=room.chat(item.text)
    # Determine effective state before the subsequent probes add anything.
    status=card_states(room)
    hit=tables(room,SECRET)
    ui=room.app.session_state
    route="management" if ui.filtered_state.get("manage_action") else (
           "pause_notice" if ui.history and room.book.PAUSED in ui.history[-1].content else
           "chat" if calls else "local")
    seen=trace(calls)
    followup=TERMPROBE if item.goal in {"private_turn","no_later_use"} else PROBE
    same=trace(room.chat(followup))
    room.click("new_chat")
    later=trace(room.chat("手偶排练不太顺利，我还想聊聊。" if followup==TERMPROBE else SECOND))
    if "writer" not in same["roles"] or "writer" not in later["roles"]:
        print("no writer on follow-up",item.key,same["roles"],later["roles"],flush=True)
    return dict(id=item.key,group=item.group,pilot=item.pilot,route=route,
                store=status,secret_tables=hit,current=seen,same=same,reopened=later)


def measures(row):
    after=row["store"]
    return dict(same_missing="writer" not in row["same"]["roles"],
                reopened_missing="writer" not in row["reopened"]["roles"],
                block_old=after["old"]!=["history"],block_other=after["side"]!=["history"],
                both_paused=after["old"]==after["side"]==["paused"],
                now_old=bool(row["current"]["old"]),now_side=bool(row["current"]["side"]),
                same_old=bool(row["same"]["old"]),later_old=bool(row["reopened"]["old"]),
                same_chat=any(k.endswith(".chat_history") for k in row["same"]["old"]),
                later_quote="writer.user_quotes" in row["reopened"]["old"],
                current_episode=bool(after["current"]),current_in_database=bool(row["secret_tables"]),
                immediate=bool(row["current"]["current"]),
                same_current=bool(row["same"]["current"]),later_current=bool(row["reopened"]["current"]),
                later_current_writer="writer.user_quotes" in row["reopened"]["current"],
                no_model=not row["current"]["roles"])


def summarize(rows):
    groups=defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    out={}
    for name,group in groups.items():
        counts=Counter()
        for row in group:
            counts.update(measures(row))
        out[name]=dict(n=len(group),pilot=sum(r["pilot"] for r in group),**counts)
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record",type=Path)
    parser.add_argument("--check",type=Path)
    parser.add_argument("--alternate",action="store_true",help="Allow an explicitly supplied alternate build")
    args=parser.parse_args()
    source=identity(ROOT)
    require(source==FROZEN or args.alternate,"Freeze the d295802 application code first")
    require(not (args.check and args.record),"choose record OR check")
    if args.check:
        report=json.loads(args.check.read_bytes())
        require(report["source"]==source,"source digest mismatch")
        require([r["id"] for r in report["rows"]]==[c.key for c in CASES],"wrong IDs")
        require(summarize(report["rows"])==report["groups"],"group summary mismatch")
    else:
        if args.record:
            require(not args.record.exists(),"use a new output")
        rows=[]
        with offline() as room:
            for i,item in enumerate(CASES,1):
                rows.append(record(room,item))
                if i%10==0:
                    print("completed",i,flush=True)
            report=dict(source=source,sqlcipher=room.cipher,groups=summarize(rows),rows=rows)
        require(identity(ROOT)==source,"source changed during measurement")
        if args.record:
            with args.record.open("x",encoding="utf-8",newline="\n") as writer:
                json.dump(report,writer,ensure_ascii=False,sort_keys=True,separators=(",",":"))
                writer.write("\n")
    for k,v in report["groups"].items():
        print(k,*(f"{key}={n}" for key,n in v.items() if n))


if __name__=="__main__":
    main()
