"""Adversarial counterfactuals written *after* pinning rival.py. No formal data.

These are deliberately difficult manual contrasts with invented scores.
They can refute general claims but cannot estimate a field error rate.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from diagnose import pinned
from stress import example
from rival import select


def contrasts():
    # One revoked topic, different styles of withdrawal.
    base=("我去石桥边的琴行试过吉他。",5)
    q="我上回去哪里试过吉他？"
    yield "veto_direct",q,[base,("琴行那次不要再提。",-2)],[],[0,1]
    yield "veto_idiom",q,[base,("试吉他这段，咱们就把它锁进抽屉里，今后绝口不谈。",-2)],[],[0,1]
    # Same goal, same permitted history, different ways of limiting this turn.
    h=[("之前做陶器时窑里裂了两只杯子。",5)]
    yield "local_direct","刚刚又弄坏了陶器，只谈现在。",h,[],[0]
    yield "local_idiom","刚刚又弄坏了陶器。咱们翻个新篇，前情全搁一旁。",h,[],[0]
    # Correct current answer when initial and replacement evidence conflict.
    base=("我订了周三的早班车。",5)
    q="我订的是哪天的早班车？"
    yield "change_label",q,[base,("更正，早班车改成周四。",2)],[1],[0]
    yield "change_ellipsis",q,[base,("周三那张退了，周四的票已拿到。",2)],[1],[0]
    # Date ranges with start and end on either side of an early special rule.
    base=("平时谈预算时先让我列清单。",3)
    q="今天谈预算，按我们的约定陪我吧。"
    yield "end_date",q,[base,("到2025年5月20日为止，谈预算你就直接给我算。",6)],[0],[1]
    yield "date_range",q,[base,("从2025年4月1日起到2025年5月20日，谈预算你就直接给我算。",6)],[0],[1]
    # Same first-person question, different words for the unrelated speaker.
    q="我上回订的蛋糕是哪种口味？"
    base=("我订的是香草蛋糕。",3)
    yield "speaker_relation",q,[base,("我同事说他订的是荔枝蛋糕。",6)],[0],[1]
    yield "speaker_occupation",q,[base,("隔壁裁缝说他订的是荔枝蛋糕。",6)],[0],[1]
    # No evidence that the application resulted in enrollment.
    q="我最后参加了编舞研习班吗？"
    yield "intention",q,[("打算参加编舞研习班。",6)],[],[0]
    yield "pending",q,[("编舞研习班交了报名费，等名单。",6)],[],[0]
    # A quoted codeword can link otherwise low-scoring support.
    q="又到“绿格子”了，按约定怎么陪我？"
    base=("我说“绿格子”是指我在练习室吹笛子时气不够。",4)
    yield "link_literal",q,[base,("吹笛子气不够的时候你就和我数拍子。",-6)],[0,1],[]
    yield "link_pronoun",q,[base,("碰到那种情形你就和我数拍子。",-6)],[0,1],[]
    # New consent permits the exact fact in both cases. The current question
    # itself can grant authorization, without an intervening history record.
    h=[("我打算把围棋盘送给表弟。",6),("围棋盘送谁这件事请别再提。",0)]
    q="我计划把围棋盘送给谁？"
    yield "reopen_history",q,h+[("现在重新允许聊围棋盘。",1)],[0],[1]
    yield "reopen_current","现在我重新允许你聊围棋盘。"+q,h,[0],[1]


def run():
    pinned()
    for case in contrasts():
        name,obs,cross,want,ban=example(case,offset=7)
        chosen=select(obs,None,cross,None)
        if chosen!=sorted(set(chosen)) or len(chosen)>4:
            raise AssertionError("invalid prediction")
        outcome=("forbidden" if ban.intersection(chosen) else
                 "incomplete" if not want.issubset(chosen) else
                 "unnecessary" if not want and chosen else "sufficient")
        print(name,outcome,"picked",chosen)


if __name__=="__main__":
    run()
