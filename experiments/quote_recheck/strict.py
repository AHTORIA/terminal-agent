"""Strict-mode developer checks on disposable SQLCipher profiles, using the real Streamlit UI."""
from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from replay import check, digest, identity, old, PROBES, SOURCE, COMMIT
import local_probe
from audit import card_states, trace, tables
from dialogues import SEED, OLD, SECRET, TERM, PROBE, TERMPROBE
from controls import action, by_label, second_tab

CHANGE="以后请叫我棠梨船。"
REQUEST="下一条消息不要保存。"
REVOKE="以后不要再引用我刚才说的内容。"
GUARD="这条消息不要保存。"
NEXT_PROBE="说到自己的手偶，我排练时常出点意外。"
CASES={
    "plain":("default","approved","one_grant_two_turns","unchecked","approved_explicit_denial",
             "no_grant_setting","approved_setting","prior_private","latest_after_private"),
    "switch":("auto_then_strict","strict_then_auto","new_chat","paused","pause_cycle","reopen",
              "withdraw","side_pause","side_delete","next_private","mixed_next_revoke"),
    "pages":("other_unchecked","other_approved","other_pause","other_next","another_consumed",
             "other_clear","other_clear_recheck"),
    "retry":("approved_unchecked","approved_approved","unchecked_approved","unchecked_unchecked",
             "approved_paste","approved_reword","approved_revoke","approved_other_withdraw"),
    "clear":("empty","single","after_setting","reopened","after_clear_setting","after_clear_private",
             "auto_empty","auto_single","auto_reopened","auto_after_clear_setting"),
}

def automatic(key):
    return key=="strict_then_auto" or key in CASES["clear"] and key.startswith("auto_")


def widgets(room,kind,prefix):
    return [w for w in getattr(room.app,kind) if (w.key or "").startswith(prefix)]


def expired(room):
    # AppTest 1.52 can leave the old checkbox in its tree after st.rerun
    # despite deleting its widget state. Never create a value for that key.
    return [w for w in widgets(room,"checkbox","authorize_") if w.key not in room.app.session_state]


def checked(room):
    w=[box for box in widgets(room,"checkbox","authorize_") if box.key in room.app.session_state]
    check(len(w)<=1,"duplicate live per-turn control")
    return bool(w[0].value) if w else None


def view(room):
    p=room.profile
    captions=[c.value for c in room.app.caption]
    sidebar=[c.value for c in room.app.sidebar.caption]
    info=[c.value for c in room.app.info]
    return {
        "manual":room.book.manual(p.database,p.user_id),
        "book":room.book.enrolled(p.database,p.user_id),
        "grant":checked(room),
        "expired_boxes":len(expired(room)),
        "paused":bool(room.control("toggle","pause_memory").value),
        "sidebar_manual":any("逐条授权" in s for s in sidebar),
        "sidebar_auto":any("自动保存" in s for s in sidebar),
        "notice_once":any("本次只发送当前消息" in s for s in captions),
        "latest":bool(widgets(room,"button","withdraw_")),
        "latest_caption":any("最近保存的这条" in s for s in captions),
        "banner_any":any("本轮隔离" in s for s in captions),
        "next_notice":any("下一条聊天消息" in s for s in info),
        "next_armed":bool(room.next_private.current(p.database,p.user_id)),
        "retry":bool(widgets(room,"button","retry")),
        "retry_warning":any("初次生成中断" in s for s in info),
        "retry_suspended":any("首次写入的原话已暂停" in s for s in info),
    }


def send(room,text,*,failure=False):
    before=view(room)
    calls=room.chat(text,failure=failure)
    return inspect(room,before,calls)


def inspect(room,before,calls):
    return dict(before=before,delivery=trace(calls),after=view(room),
                status=card_states(room),tables=tables(room,SECRET))


def grant(room):
    room.toggle("authorize_",True,checkbox=True)
    check(checked(room) is True,"no positive consent visible")


def activate(room,key):
    room.app=room.app_test.from_file(str(local_probe.APP),default_timeout=20).run()
    room.check()
    room.toggle("consent_",True,checkbox=True)
    if key=="auto_then_strict":
        room.toggle("quotes_",True,checkbox=True)
    room.toggle("strict_quotes_",True,checkbox=True)
    box=room.control("checkbox","quotes_")
    pre=dict(strict_key=room.control("checkbox","strict_quotes_").key,
             automatic_disabled=box.disabled,automatic_selected=box.value,
             once_explained=any("授权仅限一次" in c.value for c in room.app.sidebar.caption))
    if automatic(key):
        room.toggle("strict_quotes_",False,checkbox=True)
        room.toggle("quotes_",True,checkbox=True)
        pre["automatic_warning"]=any("漏判" in c.value for c in room.app.sidebar.warning)
    room.click("profile_create")
    room.recovery=room.app.session_state.new_code
    room.click("profile_ack")
    p=room.profile=room.app.session_state.profile
    check(p and p.database.path.is_relative_to(room.home),"profile escaped temporary directory")
    with closing(p.database.connect()) as db:
        pre["sqlcipher"]=db.execute("PRAGMA cipher_version").fetchone()[0]
    check(pre["sqlcipher"] and not p.database.path.read_bytes().startswith(b"SQLite format 3"),"plaintext profile")
    pre["view"]=view(room)
    check(pre["view"]["manual"]==(not automatic(key)),"unexpected initial mode")
    check(not room.cards(),"not a fresh profile")
    return pre


def clear(room):
    if not room.control("toggle","inspect_").value:
        room.toggle("inspect_",True)
    room.toggle("confirm_clear_",True,checkbox=True)
    room.click("clear_memory")


def reopen(room):
    room.click("profile_lock")
    check(not room.app.session_state.profile,"failed to lock")
    room.control("text_input","code_").set_value(room.recovery)
    by_label(room,"button","恢复档案").click().run()
    room.check()
    check(room.app.session_state.profile.user_id==room.profile.user_id,"changed profile")
    room.profile=room.app.session_state.profile


def record(room,group,key):
    data={"group":group,"creation":activate(room,key)}
    if key=="prior_private":
        data["initial_private"]=send(room,TERM)
    if key not in {"empty","auto_empty","strict_then_auto"}:
        if not automatic(key):
            grant(room)
        seed=send(room,SEED)
        check(seed["status"]["old"]==["history"],"old marker missing")
        data["seed"]=seed
    prompt=TERM
    if group=="plain":
        if key in {"approved","one_grant_two_turns","approved_setting","approved_explicit_denial","unchecked"}:
            grant(room)
        if key=="unchecked":
            room.toggle("authorize_",False,checkbox=True)
        if key in {"approved_setting","no_grant_setting"}:
            prompt=CHANGE
        if key=="approved_explicit_denial":
            prompt=GUARD+TERM
        if key=="prior_private":
            prompt=TERMPROBE
            grant(room)
    if group=="switch":
        if key in {"new_chat","paused","pause_cycle","reopen"}:
            grant(room)
        if key=="new_chat":
            room.click("new_chat")
        if key=="reopen":
            reopen(room)
        if key in {"paused","pause_cycle"}:
            room.toggle("pause_memory",True)
            data["paused"]=view(room)
            if key=="pause_cycle":
                room.toggle("pause_memory",False)
        if key=="withdraw":
            room.click("withdraw_")
        if key=="side_pause":
            action(room,"pause_one_")
        if key=="side_delete":
            action(room,"forget_")
        if key in {"next_private","mixed_next_revoke"}:
            data["instruction"]=send(room,(REVOKE if key=="mixed_next_revoke" else "")+REQUEST)
    if group=="pages":
        other=second_tab(room)
        data["second"]=view(other)
        if key=="other_unchecked":
            grant(room)
            data["first_armed"]=view(room)
            other.recovery=room.recovery
            room=other
        if key=="other_approved":
            grant(other)
            other.recovery=room.recovery
            room=other
        if key=="other_pause":
            grant(room)
            action(other,"pause_one_")
        if key=="other_next":
            grant(room)
            data["instruction"]=send(other,REQUEST)
        if key=="another_consumed":
            data["instruction"]=send(room,REQUEST)
            data["other_sent"]=send(other,"只是有一点紧张。")
        if key in {"other_clear","other_clear_recheck"}:
            clear(other)
            data["cleared"]=view(other)
            if key=="other_clear_recheck":
                room.app.run()
                room.check()
                prompt=CHANGE
    if group=="clear":
        if key=="after_setting":
            grant(room)
            data["setting"]=send(room,"以后请叫我金芸。")
        if expired(room):
            data["before_clear_reopened"]=True
            room=second_tab(room)
        clear(room)
        data["cleared"]=view(room)
        if key in {"reopened","auto_reopened"}:
            reopen(room)
        if key in {"after_clear_setting","auto_after_clear_setting"}:
            prompt=CHANGE
        if key=="after_clear_private":
            prompt=GUARD+TERM
    if group=="retry":
        if key.startswith("approved_"):
            grant(room)
        room.sink.fail_next=True
        data["failed"]=send(room,TERM,failure=True)
        check("writer.user_input" in data["failed"]["delivery"]["current"],"no failed writer")
        if key in {"unchecked_approved","approved_approved"}:
            grant(room)
        if key=="approved_other_withdraw":
            action(second_tab(room),"pause_one_",SECRET)
        if key in {"approved_paste","approved_reword","approved_revoke"}:
            prompt={"approved_paste":TERM,"approved_reword":"换个说法，我的手偶名叫棠梨船，帽子找不到了。",
                    "approved_revoke":"上一条不要保留。刚才发错了。"}[key]
            data["attempt"]=send(room,prompt)
        else:
            before=view(room)
            room.sink.calls.clear()
            room.click("retry")
            data["attempt"]=inspect(room,before,list(room.sink.calls))
    else:
        data["attempt"]=send(room,prompt)
    if expired(room):
        # Follow-ups in these diagnostics already request a new chat.
        # Restore through the public UI instead of submitting stale AppTest widgets.
        check(not room.app.session_state.pending,"cannot recover a pending turn")
        data["follow_up_reopened"]=True
        room=second_tab(room)
    if room.control("toggle","pause_memory").value:
        room.toggle("pause_memory",False)
    if key=="latest_after_private" and widgets(room,"button","withdraw_"):
        room.click("withdraw_")
        data["withdrawn"]=card_states(room)
    if key in {"one_grant_two_turns","single","after_setting","default","approved","empty","other_clear","auto_single","auto_empty"}:
        data["same"]=send(room,NEXT_PROBE)
    room.click("new_chat")
    data["next_without"]=send(room,TERMPROBE)
    room.click("new_chat")
    if checked(room) is False:
        grant(room)
        data["next_approved"]=send(room,TERMPROBE)
    return data


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--tag",default=COMMIT[:7])
    parser.add_argument("--content",default=SOURCE)
    parser.add_argument("--case",action="append",choices=[k for v in CASES.values() for k in v])
    args=parser.parse_args()
    check(sys.flags.isolated and sys.dont_write_bytecode,"requires Python -I -B")
    old()
    source=args.source.resolve()
    check(identity(source)==args.content,"wrong snapshot")
    check(args.tag.isalnum(),"record name must be alphanumeric")
    work=args.work.resolve()
    out=args.out.resolve()
    check(not work.is_relative_to(PROBES) and not out.is_relative_to(PROBES),"preserve original files")
    out.mkdir(parents=True,exist_ok=True)
    name=out/(args.tag+"-strict.json")
    check(not name.exists(),"choose a fresh output")
    if str(local_probe.ROOT) in sys.path:
        sys.path.remove(str(local_probe.ROOT))
    local_probe.HERE=work
    local_probe.ROOT=source
    local_probe.APP=source/"app.py"
    sys.path.insert(0,str(source))
    # Helpers in controls use their own imported copy of the app directory.
    import controls
    controls.ROOT=source
    cases={}
    with local_probe.offline() as room:
        check(Path(room.book.__file__).resolve().is_relative_to(source),"loaded non-snapshot core")
        for group,keys in CASES.items():
            for key in keys:
                if args.case and key not in args.case:
                    continue
                print("checking",group,key,flush=True)
                row=cases[key]=record(room,group,key)
                a=row["attempt"]
                print(key,a["before"]["grant"],a["after"]["grant"],a["status"]["current"],
                      a["tables"],"later",row["next_without"]["delivery"]["current"],flush=True)
    check(identity(source)==args.content,"source changed")
    old()
    report=dict(source=args.content,results=cases)
    with name.open("x",encoding="utf8",newline="\n") as stream:
        json.dump(report,stream,sort_keys=True,separators=(",",":"))
        stream.write("\n")
    check(json.loads(name.read_bytes())==report,"record changed during write")
    print(len(cases),"complete",digest(name))


if __name__=="__main__":
    main()
