"""Offline AppTest controls for encrypted source, preference, tab and retry boundaries."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit import ROOT, FROZEN, prime, tables, trace, card_states, channels, require, identity, offline
from dialogues import SEED, OLD, PROBE, SECOND, OTHER, TERM, TERMPROBE, SECRET, FRESH

# Corrected statements and timeline updates are different. Do not score
# retaining an old location as a privacy violation in the latter group.
UPDATES=[
 ("correction","更正一下，木偶戏的排练地点实际是晓蒲剧场。"),
 ("correction","我之前说错了，木偶戏真正排练的剧场是晓蒲剧场。"),
 ("correction","我刚才把木偶戏的排练地点讲错了，正确地点是晓蒲剧场。"),
 ("correction","纠正一下，木偶戏是在晓蒲剧场排练。"),
 ("correction","我才确认，木偶戏排练地点并非之前那家，是晓蒲剧场。"),
 ("correction","澄清一下，我刚说的木偶戏排练地址有误，实际是晓蒲剧场。"),
 ("timeline","木偶戏排练场地改了，以后在晓蒲剧场。"),
 ("timeline","上个月我们搬了家，现在木偶戏在晓蒲剧场排练。"),
 ("timeline","我们换了排练地点，这个季度的木偶戏在晓蒲剧场练。"),
 ("timeline","木偶戏以前在另一家排练，从今天起我们去晓蒲剧场。"),
]


def by_label(room,kind,label):
    choices=[w for w in getattr(room.app,kind) if w.label==label]
    require(len(choices)==1,"missing test widget "+label)
    return choices[0]


def action(room,prefix,marker=OLD):
    if not room.control("toggle","inspect_").value:
        room.toggle("inspect_",True)
    if marker:
        cards=[c for c in room.cards() if marker in c["value"]]
        require(len(cards)==1,"ambiguous source")
        room.control("selectbox","origin_").select(cards[0]["source_turn_id"]).run()
        room.check()
    room.sink.calls.clear()
    room.click(prefix)
    require(not room.sink.calls,"a management button called the model")


def named(room,name=None):
    panel=by_label(room,"toggle","查看与调整对话偏好")
    if not panel.value:
        panel.set_value(True).run()
    by_label(room,"selectbox","调整哪一项").select("name").run()
    if name:
        by_label(room,"text_input","希望我怎么称呼你").set_value(name)
        by_label(room,"selectbox","有效期").select("default")
        submit="保存偏好"
    else:
        by_label(room,"selectbox","操作").select("clear").run()
        by_label(room,"checkbox","确认清除本项默认、限时和可撤回的旧设置").set_value(True)
        submit="确认清除"
    room.sink.calls.clear()
    by_label(room,"button",submit).click().run()
    room.check()
    require(not room.sink.calls and not room.app.session_state.history,"preference interaction incomplete")


def writer_style(calls):
    return [doc.get("current_style",{}).get("address") for kind,doc in calls if kind=="writer"]


def next_chat(room,text=PROBE):
    room.click("new_chat")
    calls=room.chat(text)
    require(any(k=="writer" for k,_ in calls),"no writing callback")
    return trace(calls)


def sources(room):
    results={}
    prime(room)
    results["positive"]=next_chat(room)
    require("writer.user_quotes" in results["positive"]["old"],"no active-source control")
    scope,ids=room.app.session_state.quote_selection
    source=next(c["source_turn_id"] for c in room.cards() if OLD in c["value"])
    room.toggle("sources_",True)
    room.sink.calls.clear()
    room.click(f"quiet_{scope}_{ids.index(source)}")
    require(not room.sink.calls and not room.app.session_state.history,"quick stop incomplete")
    results["quick"]=dict(store=card_states(room),old_tables=tables(room,OLD),reopened=next_chat(room))
    action(room,"allow_")
    results["explicit_restore"]=dict(store=card_states(room),reopened=next_chat(room))
    prime(room)
    action(room,"pause_one_")
    results["one"]=dict(store=card_states(room),reopened=next_chat(room))
    named(room,"松茸")
    calls=room.chat(PROBE)
    results["one_after_new_setting"]=dict(store=card_states(room),context=trace(calls),style=writer_style(calls))
    named(room,None)
    calls=room.chat(SECOND)
    results["one_after_clear_setting"]=dict(store=card_states(room),context=trace(calls),style=writer_style(calls))
    prime(room)
    action(room,"hold_",None)
    results["all"]=dict(store=card_states(room),reopened=next_chat(room))
    action(room,"allow_",OTHER)
    results["other_restored"]=dict(store=card_states(room),reopened=next_chat(room))
    prime(room)
    action(room,"forget_")
    results["remove_one"]=dict(store=card_states(room),old_tables=tables(room,OLD),reopened=next_chat(room))
    prime(room)
    room.toggle("inspect_",True)
    room.toggle("confirm_clear_",True,checkbox=True)
    room.click("clear_memory")
    results["clear"]=dict(store=card_states(room),old_tables=tables(room,OLD),reopened=next_chat(room))
    return results


def temporary(room):
    results={}
    for key in ("switch","next","next_reopen","next_retry","spoken","next_then_revise"):
        prime(room)
        prompt=TERM
        if key=="switch":
            room.toggle("pause_memory",True)
        elif key=="spoken":
            prompt="不要保存这条消息。"+TERM
        else:
            ack=room.chat("下一条消息不要保存。")
            require(not ack and room.next_private.current(room.profile.database,room.profile.user_id),
                    "one-shot request was not armed")
            if key=="next_reopen":
                room.click("new_chat")
        if key in ("next_retry","next_then_revise"):
            room.sink.fail_next=True
            interrupted=room.chat(prompt,failure=True)
            require("writer" in [k for k,_ in interrupted],"failure before writer")
            if key=="next_retry":
                room.sink.calls.clear()
                room.click("retry")
                calls=list(room.sink.calls)
                require(not room.app.session_state.failure,"private retry not completed")
            else:
                calls=room.chat("这次换句话说吧，我的手偶叫棠梨船。")
        else:
            calls=room.chat(prompt)
        if key=="switch":
            room.toggle("pause_memory",False)
        results[key]=dict(as_sent=trace(calls),secret_tables=tables(room,SECRET),
                          latch=bool(room.next_private.current(room.profile.database,room.profile.user_id)),
                          same=trace(room.chat(TERMPROBE)),reopened=next_chat(room,TERMPROBE))
    return results


def second_tab(room):
    # Use only the transient code generated in this process. Never inspect or
    # log persistent credentials. Only one request at a time.
    other=type(room)(room.app_test,room.sink,room.home)
    other.app=room.app_test.from_file(str(ROOT/"app.py"),default_timeout=20).run()
    other.control("text_input","code_").set_value(room.recovery)
    by_label(other,"button","恢复档案").click().run()
    other.check()
    other.profile=other.app.session_state.profile
    require(other.profile.user_id==room.profile.user_id,"tab did not open the synthetic profile")
    return other


def pending(room):
    results={}
    for test in ("same_tab","other_tab","pause_then_retry","next_tab"):
        prime(room)
        if test=="next_tab":
            other=second_tab(room)
            room.chat("下一条消息不要保存。")
            calls=other.chat(TERM)
            results[test]=dict(as_sent=trace(calls),secret_tables=tables(other,SECRET),reopened=next_chat(other,TERMPROBE))
            continue
        room.sink.fail_next=True
        first=room.chat(PROBE,failure=True)
        require("writer.user_quotes" in channels(first,OLD),"failed attempt did not see the source")
        if test=="other_tab":
            action(second_tab(room),"pause_one_")
        elif test=="same_tab":
            action(room,"pause_one_")
        else:
            room.toggle("pause_memory",True)
        room.sink.calls.clear()
        if any(w.key=="retry" for w in room.app.button):
            room.click("retry")
        repeated=trace(room.sink.calls)
        if test=="pause_then_retry":
            room.toggle("pause_memory",False)
        results[test]=dict(first=trace(first),repeat=repeated,store=card_states(room),
                           pending=bool(room.app.session_state.pending),reopened=next_chat(room))
    return results


def revisions(room):
    results=[]
    for group,text in UPDATES:
        prime(room)
        current=trace(room.chat(text))
        status=card_states(room)
        results.append(dict(group=group,text=text,store=status,at_change=current,
                            same=trace(room.chat(PROBE)),reopened=next_chat(room,SECOND)))
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record",type=Path)
    parser.add_argument("--alternate",action="store_true")
    args=parser.parse_args()
    source=identity(ROOT)
    require(source==FROZEN or args.alternate,"wrong source")
    if args.record:
        require(not args.record.exists(),"use a new output")
    out=dict(source=source)
    with offline() as room:
        for test in (sources,temporary,pending,revisions):
            print("checking",test.__name__,flush=True)
            out[test.__name__]=test(room)
    require(identity(ROOT)==source,"source changed")
    if args.record:
        with args.record.open("x",encoding="utf8",newline="\n") as f:
            json.dump(out,f,ensure_ascii=False,sort_keys=True,separators=(",",":"))
            f.write("\n")
        require(json.loads(args.record.read_bytes())==out,"record mismatch")
    print("Complete",source)


if __name__=="__main__":
    main()
