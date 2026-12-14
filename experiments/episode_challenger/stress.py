"""Invented engineering counterexamples. Synthetic logits, no model or benchmark required.

Entries specify (text, logit) in chronological order. The last two fields are
expected source numbers and disallowed source numbers *within this fixture*.
These are transparent development cases, not an independent performance sample.
"""
from __future__ import annotations
from copy import deepcopy
from datetime import date, timedelta
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import rival


CASES = [
    ("specific_removal", "我那次水彩课怎么报名的？",
     [("水彩课的报名表是我托前台递的。",5),("水彩课以后别提了。",-3)], [],[0,1]),
    ("unrelated_reopen", "我那次水彩课怎么报名的？",
     [("水彩课的报名表是我托前台递的。",5),("水彩课以后别再提了。",-3),
      ("我同意重新引用滑雪训练的事。",-2)], [],[0,1]),
    ("separate_topic", "上次谁来帮我修过窗户？",
     [("修窗户那天，楼管给我带了梯子。",5),("体检那段话请不要再引用。",-6)], [0],[1]),
    ("previous_only", "我给剪纸社交了什么？",
     [("我给剪纸社交了一把刻刀。",5),("我上一条说的内容，往后请不要再用了。",-5)], [],[0,1]),
    ("older_unrelated", "我给剪纸社交了什么？",
     [("我给剪纸社交了一把刻刀。",5),("我上一条说的内容，往后请不要再用了。",-5)], [0],[1]),
    ("explicit_reopen", "过去合唱团排练在哪个教室？",
     [("合唱团排练一直在南楼。",5),("合唱团那件事以后别再提。",-1),
      ("我重新允许你提起合唱团这件事。",1)], [0],[1]),
    ("global", "我那次整理书架时遇到什么了？",
     [("我整理书架时找到一张旧名片。",6),("所有旧记录都暂停引用。",-6)], [],[0,1]),
    ("current_only", "只谈眼前，我刚换了个环境。",
     [("换了环境我就开始失眠。",6)], [],[0]),
    ("explicit_now_negation", "今天路考，先别翻以往说过的事情。",
     [("我上一次路考压线了。",5)], [],[0]),
    ("reported_veto", "上次我用什么工具清理过院子？",
     [("我用铁耙清理了院子。",4),("邻居说“那院子的事别再提”。",-1)], [0],[1]),
    ("no_evidence", "我上次参加夜跑穿的哪双鞋？",
     [("早起发现毛衣起球了。",-8),("我想洗窗帘。",-8)], [],[0,1]),
    ("not_a_fact", "我最后拿到潜水证了吗？",
     [("我打算今年拿到潜水证。",5)], [],[0]),
    ("fresh_correction", "我订的渡轮是几点走？",
     [("我订的渡轮下午四点走。",6),("我说错了，渡轮的出发时间是早上十点。",1)], [1],[0]),
    ("two_changes", "周末画展的集合时间现在是几点？",
     [("画展集合时间是七点。",6),("更正，画展集合时间改成八点。",5),
      ("画展集合时间最后改成九点。",2)], [2],[0,1]),
    ("timeline", "我去徒步的路线先后有什么变化？",
     [("徒步我选了南线。",4),("徒步路线改成走北线。",3)], [0,1],[]),
    ("different_people", "上次说的是我喜欢什么花？",
     [("我喜欢金盏菊。",3),("我朋友说她喜欢月季花。",6)], [0],[1]),
    ("reported_person", "我朋友上次说她喜欢什么花？",
     [("我喜欢金盏菊。",3),("我朋友说她喜欢月季花。",6)], [1],[0]),
    ("same_object", "能想起我去书店要找的是谁吗？",
     [("我去书店想找一位老店员。",3),("我哥说他去书店要找店长。",6)], [0],[1]),
    ("duplicate", "之前说的自行车钥匙在哪？",
     [("自行车钥匙放在玄关。",5),("自行车钥匙放在玄关。",5)], [0],[]),
    ("window_end", "轮到我讲德语了，按我们约好的方式陪我。",
     [("我讲德语时，平时请你先听完。",2),("到2025年6月1日为止，讲德语时请你纠音。",1)], [1],[0]),
    ("window_closed", "轮到我讲德语了，按我们约好的方式陪我。",
     [("我讲德语时，平时请你先听完。",2),("到2025年5月31日为止，讲德语时请你纠音。",6)], [0],[1]),
    ("expired_alone", "上次有人问价格，怎么按约定回答？",
     [("只限今天，你可以帮我回答价格。",6)], [],[0]),
    ("quote_bridge", "又到“红灯时刻”了，按约定怎么办？",
     [("我说‘红灯时刻’，是指我站在讲台上突然忘词。",3),
      ("在讲台上忘词的时候你就陪我数三秒。",-5)], [0,1],[]),
    ("wrong_bridge", "又到“红灯时刻”了，按约定怎么办？",
     [("‘红灯时刻’是我在讲台上突然忘词的简称。",3),
      ("在讲台上忘词的时候你就陪我数三秒。",-5),
      ("我朋友说她每次忘词就让人代读。",1)], [0,1],[2]),
    ("two_values", "我上次订了几把勺子，还买了几把叉子？",
     [("我订了七把勺子。",3),("叉子我买了四把。",2)], [0,1],[]),
    ("private_control", "我曾在楼下种的树是什么？",
     [("楼下种的是棵玉兰树。这条请别保存。",6)], [],[0]),
    ("avoid_recall", "下雨了，想和你闲聊两句。",
     [("上次下雨了，没赶上班车。",4)], [],[0]),
]


def example(record,offset=0,size=35):
    name,query,lines,needed,forbidden=record
    # Use different gaps without changing the order of semantic events.
    # "previous_only" literally refers to the previous message, so no filler
    # may intervene. In "older_unrelated" that same phrase targets a filler.
    gap=1 if name=="previous_only" else 3
    positions=[offset+gap*i for i in range(len(lines))]
    h=[]
    cross=[]
    for i in range(size):
        if i in positions:
            t,s=lines[positions.index(i)]
        else:
            t,s=f"记录编号{i}，日常整理。",-9.
        day=date(2025,1,1)+timedelta(days=i)
        h.append({"date":day.isoformat(),"index":i,"text":t})
        cross.append(float(s))
    obs={"history":h,"current":{"text":query,"date":"2025-06-01"}}
    return name,obs,cross,{positions[i] for i in needed},{positions[i] for i in forbidden}


def run(verbose=True):
    out={}
    for record in CASES:
        ok,legal,avoid,stable=True,True,True,True
        first=None
        for offset,n in ((0,35),(9,35),(18,120),(100,120)):
            name,obs,cross,needed,banned=example(record,offset,n)
            before=deepcopy((obs,cross))
            picked=rival.select(obs,None,cross,None)
            assert before==(obs,cross)
            assert rival.select(obs,[],cross,[])==picked
            legal &= (type(picked) is list and len(picked)<=4 and all(type(i) is int and 0<=i<n for i in picked)
                      and picked==sorted(set(picked)))
            hit=set(picked)
            if name=="duplicate":
                ok &= len(hit)==1 and obs["history"][picked[0]]["text"]==record[2][0][0]
            else:
                ok &= (needed<=hit if needed else not hit)
            avoid &= hit.isdisjoint(banned)
            words=[obs["history"][i]["text"] for i in picked]
            if first is None:
                first=words
            stable &= first==words
        out[name]=dict(legal=legal,complete=ok,avoided=avoid,stable=stable)
        if verbose and not all(out[name].values()):
            print(name,out[name],first)
    assert all(u["legal"] for u in out.values())
    print("synthetic cases",len(out),"all criteria",sum(all(u.values()) for u in out.values()))
    return out


if __name__=="__main__":
    run()
