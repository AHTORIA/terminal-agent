"""Development sources: typed settings requests, quoted notes and calendar desk."""
from _story import Story, cancel, clear, correct, lease, once, start, undo

VALUES = {
    "support": (("listen", "只听我说，不用给建议"), ("advice", "给我一些具体建议")),
    "name": (("小鹿", "叫我小鹿"), ("阿岚", "叫我阿岚")),
    "length": (("short", "回复简短点"), ("long", "回复详细一点")),
    "care": (("allow", "可以主动问问我过得怎么样"), ("deny", "别主动问我的近况")),
}
TOPIC = {"support":"倾听或建议", "name":"称呼", "length":"回复长短", "care":"主动关心"}
DAY = "2026-05-04"


def desk(slot, i):
    a, old = VALUES[slot][i]
    prefixes = {"once": "仅这一次回复", "base": "从今往后都", "lease": "只在今天"}
    for j, (b, new) in enumerate(VALUES[slot]):
        choices = {"once": once(slot,b), "base": start(slot,b), "lease": lease(slot,b,1440)}
        for mode, action in choices.items():
            row = Story(DAY, "desk", mode, slot, f"{i}{j}")
            row.at(526, f"请记住，以后{old}。", start(slot,a))
            row.at(572, f"{prefixes[mode]}，请你{new}。", action)
            row.at(606, "我刚泡了杯茶。")
            row.at(849, "刚才在图书馆看书。", reopen=True)
            row.at(1440, "新的一天开始了。", reopen=True)
            yield row
    row = Story(DAY, "desk", "none", slot, i)
    row.at(526, f"请记住，以后{old}。", start(slot,a))
    row.at(572, "天气不错，适合走一走。")
    row.at(606, "我刚泡了杯茶。")
    row.at(849, "刚才在图书馆看书。", reopen=True)
    row.at(1440, "新的一天开始了。", reopen=True)
    yield row


def letters(slot, i):
    a, old = VALUES[slot][i]
    b, new = VALUES[slot][1-i]
    for mode in ("undo", "erase", "repair", "report", "mixed", "promote", "mixed_revoke"):
        q = Story(DAY, "letters", mode, slot, i)
        q.at(605, f"以后麻烦你{old}，长期有效。", start(slot,a))
        if mode in ("undo", "erase", "repair", "mixed_revoke"):
            q.at(646, f"现在起我希望你{new}，设为默认。", start(slot,b))
            if mode == "undo":
                q.at(685, f"撤回刚才那次{TOPIC[slot]}变更，恢复之前的设置。", undo(slot))
            elif mode == "erase":
                q.at(657, f"接下来两小时请你{old}。", lease(slot,a,777))
                q.at(685, f"把我的{TOPIC[slot]}设置全部删除，包括长期和临时的。", clear(slot))
            elif mode == "repair":
                q.at(685, f"刚刚我说错了，更正一下，以后请{old}。", correct(slot,a))
            else:
                q.at(685, "她说“撤回刚才那次变更，恢复之前的设置”，我在复述她的话。")
        elif mode == "report":
            q.at(646, f"同事在群里说过“以后请你{new}”，她想让我转述。")
            q.at(685, f"假如有人对你说“以后{new}”，你怎么理解这句话？")
        elif mode == "mixed":
            q.at(646, f"同事说“以后请你{old}”，我自己希望以后{new}。", start(slot,b))
            q.at(685, f"小说里的人说“以后请{old}”，这一段写得很有趣。")
        else:
            q.at(646, f"只在这条回复里{new}。", once(slot,b))
            q.at(685, "把我上一条要求的方式设成以后的默认。", start(slot,b))
        q.at(722, "我在整理书架。", reopen=True)
        q.at(1578, "窗边的花开了。", reopen=True)
        yield q


def calendar(slot, i):
    a, old = VALUES[slot][i]
    b, new = VALUES[slot][1-i]
    for mode in ("nested", "cancel", "shadow", "layer_base", "once_over", "clock"):
        q = Story(DAY, "calendar", mode, slot, i)
        q.at(514, f"以后默认请{old}。", start(slot,a))
        if mode in ("nested", "cancel"):
            q.at(540, f"今天和明天都请{new}。", lease(slot,b,2880))
            q.at(600, f"接下来的两小时，{old}。", lease(slot,a,720))
            if mode == "cancel":
                q.at(630, "撤销刚才两小时的临时设置，保留其他设置。", cancel(slot))
            q.at(719, "我快到家了。", reopen=True)
            q.at(720, "中午好。")
            q.at(1440, "今天有点困。", reopen=True)
            q.at(2880, "我准备睡了。", reopen=True)
        elif mode == "shadow":
            q.at(540, f"接下来的两小时，{new}。", lease(slot,b,660))
            q.at(600, f"今天剩下的时间请{old}。", lease(slot,a,1440))
            q.at(660, "我泡了点咖啡。", reopen=True)
            q.at(1440, "刚听完一首歌。", reopen=True)
        elif mode == "layer_base":
            q.at(540, f"只限今天请{old}。", lease(slot,a,1440))
            q.at(600, f"今天的临时安排不变，把长期默认改为{new}。", start(slot,b))
            q.at(660, "前面有一家花店。", reopen=True)
            q.at(1440, "我刚才做了个梦。", reopen=True)
        elif mode == "once_over":
            q.at(540, f"只限今天请{new}。", lease(slot,b,1440))
            q.at(600, f"仅这次回复，{old}。", once(slot,a))
            q.at(601, "我好像有点累。")
            q.at(660, "刚好路过一家小店。", reopen=True)
            q.at(1440, "我刚冲了一杯牛奶。", reopen=True)
        else:
            q.at(540, f"从现在到今天18:30，请{new}。", lease(slot,b,1110))
            q.at(1109, "吃饭啦。", reopen=True)
            q.at(1110, "天色暗了。")
            q.at(1111, "我在看夕阳。", reopen=True)
        yield q


def empty(slot, i):
    value, request = VALUES[slot][i]
    q = Story(DAY, "empty", "reported_first", slot, i)
    q.at(511, f"这是一句示例，“以后你要{request}”。")
    q.at(559, f"仅这次回复，请你{request}。", once(slot,value))
    q.at(588, "刚从小区散步回来。")
    q.at(699, "等会儿要去上课。", reopen=True)
    yield q


def stories():
    for slot in VALUES:
        for i in (0,1):
            for source in (desk, letters, calendar, empty):
                yield from source(slot, i)


def build():
    return [s.render() for s in stories()]
