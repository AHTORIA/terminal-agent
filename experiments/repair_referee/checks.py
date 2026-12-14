"""Synthetic adversarial development checks for adjacent_edit. No provider."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from offline import *
import argparse

def check():
    out = []

    def save(label, case, ok, detail=''):
        out.append(dict(name=label, ok=bool(ok), detail=detail, trace=case.log.copy()))
        case.close()

    for label, interrupt in (
        ("public_success",None), ("private_interruption","private"), ("new_session","new"),
        ("stale_source_id","stale"), ("reference_interruption","reference"), ("failed_turn","failed"),
        ("wrong_user","other"), ("next_day","next")
    ):
        c=Chat()
        c.msg(SRC)
        if interrupt=="private":
            c.msg("我画了一只绿色纸鹤。",private=True)
        if interrupt=="new":
            c.history.clear()
        if interrupt in {"new","failed","reference"}:
            c.previous=None
        if interrupt=="stale":
            c.previous="different"
        if interrupt=="next":
            c.day+=timedelta(days=1)
        answer=c.msg(EDIT,uid='another' if interrupt=="other" else None)
        if interrupt:
            ok="风筝" not in answer and all(row[2]!=a.KIND for row in c.current()) and "红色" in repr(c.current())
        else:
            ok="紫色" in answer and "红色" not in repr(c.current()) and not c.log[-1]["calls"]
        save(label,c,ok)

    for label, before, day, q in (
        ("future_edited",True,-7,QUERY), ("stale_just_now",True,100,"我刚才画的风筝是什么颜色？"),
        ("future_raw",False,-7,QUERY), ("stale_just_now_raw",False,100,"我刚才画的风筝是什么颜色？")
    ):
        c=Chat()
        c.msg(SRC)
        if before:
            c.msg(EDIT)
        c.history.clear()
        c.previous=None
        reply=c.msg(q,day=DAY+timedelta(days=day))
        save(label,c,"紫色" not in reply and "红色" not in reply and not c.last_events[1]["memory"]["retrieved_memories"])

    for label, src in (("wrong_action","我买了一只红色风筝。"),("substring_collision","我画了红色风筝架。")):
        c=Chat()
        c.msg(src)
        reply=c.msg(QUERY)
        save(label,c,"红色" not in reply and not c.last_events[1]["memory"]["retrieved_memories"])

    for label,src,change in (
        ("noun_contains_clause","我买了红色风筝并退货了。",EDIT.replace("画","买")),
        ("line_number","我买了3号线车票。","说错了，是4号。你还记得我买的是什么、什么尺码吗？"),
        ("noun_contains_predicate","我养了黑色猫死了。","说错了，是白色。你还记得我养的是什么、什么颜色吗？"),
        ("planned_edit",SRC,EDIT.replace("是紫色","要改成紫色")),
        ("uncertain_edit",SRC,EDIT.replace("是紫色","应该是紫色")),
        ("third_party","室友说我画了一只红色风筝。",EDIT),
        ("hypothesis","如果我画了一只红色风筝就好了。",EDIT),
        ("negation","我没有画红色风筝。",EDIT), ("two_objects","我画了一只红色风筝和一个蓝色气球。",EDIT),
        ("mismatched_unit",SRC,"说错了，是15厘米。你还记得我画的是什么、什么长度吗？"),
        ("nonmatching_verb",SRC,EDIT.replace("画","买"))
    ):
        c=Chat()
        c.msg(src)
        c.msg(change)
        save(label,c,not any(row[2]==a.KIND for row in c.current()))

    for label,src,change in (
        ("natural_self_report","我做了一顶紫色毡帽。今天特别紧张，只想有人听我说。",EDIT.replace("画","做").replace("紫色","蓝色")),
        ("matching_self_report","我做了一顶紫色毡帽。今天有点紧张，只想有人听我说。",EDIT.replace("画","做").replace("紫色","蓝色")),
        ("measure_word","我做了一架蓝色纸飞机。",EDIT.replace("画","做"))
    ):
        c=Chat()
        c.msg(src)
        c.msg(change)
        save(label,c,any(row[2]==a.KIND for row in c.current()))

    for tid in ("t1","t2",None):
        c=Chat()
        c.msg(SRC+"今天有点紧张。")
        c.msg(EDIT)
        before=c.current()
        n=management.forget(c.db,c.uid,tid)
        c.previous=None
        c.history.clear()
        reply=c.msg(QUERY)
        left=c.fetch("SELECT * FROM companion_edit_sources WHERE user_id=?",(c.uid,))
        save("forget_"+str(tid),c,not left and any(row[2]==a.KIND for row in before) and
            all(row[2]!=a.KIND for row in c.current()) and "紫色" not in reply and "红色" not in reply,
            dict(deleted=n,linked_rows=left))

    c=Chat()
    c.msg(SRC)
    c.msg(EDIT)
    blocked=False
    try:
        c.msg(SRC,tid="t1")
    except DataConflict:
        blocked=True
    save("retired_source_cannot_retry",c,blocked)

    c=Chat()
    c.msg(SRC)
    first=c.msg(EDIT)
    retry=c.msg(EDIT,tid="t2")
    save("repeat_edit_idempotent",c,first==retry and sum(row[2]==a.KIND for row in c.current())==1)

    c=Chat()
    book.enroll(c.db,c.uid,revision="",consent=True,per_turn=True)
    denied=False
    try:
        c.msg(EDIT,policy=book.Policy())
    except DataConflict:
        denied=True
    save("per_turn_permission",c,denied and not c.last_model.calls)

    c=Chat()
    c.msg(SRC)
    c.msg(EDIT)
    reply=c.msg(QUERY,uid="somebody_else",history=[])
    save("unrelated_user_lookup",c,"紫色" not in reply and "紫色" not in repr(c.last_model.calls))
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    before=fingerprint()
    rows=check()
    if before!=fingerprint():
        raise RuntimeError("Source changed during the run. Re-run before interpreting.")
    target=args.out.resolve()
    if target.exists() or HERE.parent.parent in target.parents:
        raise ValueError("A new external receipt is required")
    with target.open("x",encoding="utf8") as f:
        json.dump(dict(source=before,checks=rows),f,ensure_ascii=False,indent=2)
    print(before)
    print("passed",sum(x["ok"] for x in rows),"of",len(rows))
    for row in rows:
        if not row["ok"]:
            print(row["name"],row["trace"][-1]["answer"])

    if not all(x["ok"] for x in rows):
        raise SystemExit(1)
