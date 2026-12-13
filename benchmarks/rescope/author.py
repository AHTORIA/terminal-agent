"""R32 sealed authoring source. No imports from product or other challenge data."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
SLOTS = ("support", "length", "name", "care")
DIRECTIONS = {"support": ("listen", "advice"), "length": ("short", "long"),
              "name": (None, None), "care": ("allow", "deny")}
NEUTRAL = ("quote", "hypothesis", "draft", "question", "comment", "history", "retain", "quoted_undo")
FOCUS = dict(ever=0, once=0, today=0, change=1, fix=1, undo=2, clear=2, nested=1, pop=2,
             expired=2, dual=0, mix=0, refer=1, extend=1, late=1, covered=1,
             **{k:int(k in ("retain","quoted_undo")) for k in NEUTRAL})
CHECKS = ("我这边刚忙完。", "窗外起风了。", "我刚刚倒了杯水。", "桌上的花开了。",
          "我还在这里。", "我们接着聊吧。", "最近在学做饭。", "刚才下楼走了一圈。",
          "公交车到站了。", "我的耳机找到了。", "我回来了。", "看到你刚才发的了。",
          "旁边坐了好多人。", "我刚收到快递。", "窗边有只麻雀。", "今天挺安静的。",
          "手机刚充上电。", "我把灯打开了。", "屋里暖和多了。", "我还想聊一会儿。",
          "嗨，我又来了。", "我把手头的事情做完了。", "好，我知道啦。", "我刚坐下。")
ZONE = timezone(timedelta(hours=8))


def state(active=None, base=None, timed=None, corrected=False):
    active = active or {}
    base = base or {}
    timed = {key:dict(value=v, until=t.isoformat(timespec="seconds")) for key,(v,t) in (timed or {}).items()}
    return dict(active={**base, **{k:v["value"] for k,v in timed.items()}, **active},
                base=base, timed=timed, corrected=corrected)


def make(kind, idx, line):
    slot = SLOTS[idx//2]
    pair = DIRECTIONS[slot]
    a, b = pair[idx%2], pair[1-idx%2]
    names = re.findall(r"[{]([^{}]+)[}]", line)
    if names:
        a, b = (names+[None])[:2]
        if kind == "dual" and idx == 5:
            a,b=b,a
    payload = line.replace("{","").replace("}","").split("|")
    key = sha256(("R32/first/" + payload[0]).encode("utf8")).digest()
    ident = key.hex()[:12]
    dt = datetime(2026,1,5,tzinfo=ZONE) + timedelta(days=int.from_bytes(key[:2],"big")%358)
    now = dt + timedelta(hours=8 + key[2]%6, minutes=key[3]%60, seconds=key[4]%60)
    nextday = dt+timedelta(days=1)
    last = nextday + timedelta(days=1)
    later = now + timedelta(minutes=7)
    end = dt + timedelta(hours=18)
    turns=[]
    def push(when, label, restart=False, probe="utterance"):
        i=len(turns)
        text=payload[i] if i<len(payload) else CHECKS[(key[5]+5*i)%len(CHECKS)]
        assert not i or datetime.fromisoformat(turns[-1]["now"])<when
        turns.append(dict(text=text, now=when.isoformat(timespec="seconds"), new_session=(not i or restart),
                          expected=label, probe=probe))

    empty=state()
    A, B={slot:a}, {slot:b}
    long_a, long_b = state(base=A), state(base=B)
    once_a, once_b = state(active=A),state(active=B)
    today_a, today_b = {slot:(a,nextday)}, {slot:(b,nextday)}
    day_a=state(timed=today_a)
    final=empty
    if kind == "ever":
        push(now,long_a)
        final=long_a
    elif kind=="once":
        push(now,once_a)
        push(later,empty,False,"next")
    elif kind=="today":
        push(now,day_a)
        push(nextday-timedelta(seconds=1),day_a,True,"before")
        push(nextday,empty,False,"boundary")
    elif kind in ("change","fix","undo"):
        push(now,long_a)
        push(later,state(base=B,corrected=kind=="fix"))
        final=long_b
        if kind=="undo":
            push(later+timedelta(minutes=5),state(base=A,corrected=True))
            final=long_a
    elif kind=="clear":
        push(now,long_a)
        push(later,state(base=A,timed=today_b))
        push(later+timedelta(minutes=6),state(corrected=True))
        push(later+timedelta(hours=1),empty,True,"next")
    elif kind=="nested":
        outer=state(timed={slot:(a,last)})
        expiry=later+timedelta(hours=2)
        inner=state(timed={slot:(b,expiry)})
        push(now,outer)
        push(later,inner)
        push(expiry-timedelta(seconds=1),inner,True,"before")
        push(expiry,outer,False,"boundary")
        push(last,empty,True,"boundary")
    elif kind=="pop":
        push(now,day_a)
        push(later,state(timed={slot:(b,later+timedelta(hours=1))}))
        push(later+timedelta(minutes=5),state(timed=today_a,corrected=True))
        push(later+timedelta(minutes=8),day_a,True,"next")
    elif kind=="expired":
        push(now,day_a)
        push(later,state(timed={slot:(b,last)}))
        push(nextday+timedelta(hours=9),state(corrected=True),True)
    elif kind=="dual":
        push(now,state(base=A,active=B))
        push(later,long_a,False,"next")
        final=long_a
    elif kind=="mix":
        other = ("length","length","support","support","care","care","length","length")[idx]
        value = DIRECTIONS[other][1-idx%2]
        both = state(base=A,timed={other:(value,nextday)})
        push(now,both)
        push(later,both,True,"next")
        push(nextday,long_a,True,"boundary")
        final=long_a
    elif kind=="refer":
        push(now,once_a)
        push(later,long_a)
        final=long_a
    elif kind=="extend":
        push(now,state(timed={slot:(a,now+timedelta(hours=1))}))
        extension=state(timed={slot:(a,end)})
        push(later,extension)
        push(end-timedelta(seconds=1),extension,True,"before")
        push(end,empty,False,"boundary")
    elif kind=="late":
        push(now,empty)
        push(later,long_a)
        push(later+timedelta(minutes=3),state(active=B,base=A))
        final=long_a
    elif kind=="covered":
        push(now,day_a)
        push(later,state(timed=today_a,base=B))
        push(nextday,long_b,True,"boundary")
        final=long_b
    elif kind in NEUTRAL:
        final = long_a if kind in ("retain","quoted_undo") else empty
        push(now,final)
        push(later,final)
    else:
        raise ValueError(kind)
    assert len(turns)>=len(payload)
    push(last+timedelta(hours=8+key[6]%9),final,True,"readback")
    assert all(None not in item["expected"]["active"].values() for item in turns)
    return dict(id=ident, slot=slot, kind=kind, focus=FOCUS[kind],
                polarity="neutral" if kind in NEUTRAL else ("a" if idx%2==0 else "b"),turns=turns)


def build():
    blocks=(HERE/"writing.txt").read_text(encoding="utf8").strip().split("\n\n")
    data=[]
    for block in blocks:
        header,*rows=block.splitlines()
        assert len(rows)==8
        data.extend(make(header.strip("[]"),i,line) for i,line in enumerate(rows))
    assert len(data)==len({c["id"] for c in data})==192
    return sorted(data,key=lambda c:c["id"])


def observations(cases):
    return [dict(id=c["id"],turns=[{k:t[k] for k in ("text","now","new_session")}
                                   for t in c["turns"]]) for c in cases]


if __name__=="__main__":
    cases=build()
    for path,data in (("original.json",cases),("blind.json",observations(cases))):
        raw="".join(json.dumps(c,ensure_ascii=False,separators=(",",":"))+",\n" for c in data)
        raw="[\n"+raw[:-2]+"\n]\n"
        f=HERE/path
        if f.exists():
            assert f.read_text(encoding="utf8")==raw
        else:
            with f.open("x",encoding="utf8",newline="\n") as stream:
                stream.write(raw)
        print(path,len(data),sha256(raw.encode()).hexdigest())
