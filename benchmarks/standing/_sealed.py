"""Independent test source families. Do not open until the application is frozen."""
from _story import Story, cancel, clear, correct, lease, once, start, undo

V = {
    "support": ("listen", "advice"),
    "length": ("short", "long"),
    "name": ("木棉", "小拓"),
    "care": ("allow", "deny"),
}
# Each source has independently written utterances. The two columns are semantic
# alternatives, not linguistic transformations of development sentences.
NOTE = {
    "support": ("听我倾诉就行，别出主意", "帮我出出主意，给个解决办法"),
    "length": ("答两句就好，尽量简短", "说细些，来龙去脉都讲讲"),
    "name": ("喊我木棉", "喊我小拓"),
    "care": ("你可以主动来问候我", "你不要主动来问候我"),
}
SCRIPT = {
    "support": ("听着就好，先别给方案", "给我想个可行的方案"),
    "length": ("答复我时长话短说", "回答时请详细展开"),
    "name": ("用“木棉”来称呼我", "用“小拓”来称呼我"),
    "care": ("允许你主动问候我", "不允许你主动问候我"),
}
SHIFT = {
    "support": ("安静听我讲，不用想办法", "帮我想想该怎么办，给点建议"),
    "length": ("说得短一些", "多说几句，把细节讲清楚"),
    "name": ("管我叫木棉", "管我叫小拓"),
    "care": ("主动问问我最近怎么样也可以", "不要主动打听我的近况"),
}
RAIL = {
    "support": ("只听我倾诉，别提建议", "请给我出个主意"),
    "length": ("用一两句简短的话回答", "请把回答写得详尽一些"),
    "name": ("称我为木棉", "称我为小拓"),
    "care": ("我同意你主动问我最近好不好", "我不同意你主动问我最近好不好"),
}
TOPIC = {"support":"陪我聊心事的方式", "name":"对我的叫法", "length":"答复的篇幅", "care":"主动问候的权限"}
REPORTED = {
    "support": ("只听他讲而不给方案", "帮他出主意给个方案"),
    "length": ("给他答复时长话短说", "回答他时详细展开"),
    "name": ("管他叫木棉", "管他叫小拓"),
    "care": ("可以主动问候他", "不可以主动问候他"),
}


def voice_notes(s, i):
    old = V[s][i]
    for j in (0, 1):
        target = V[s][j]
        for mode, phrase, act in [
            ("once", "只管你接下来这一条回答", once(s,target)),
            ("base", "这条请长期记下来，往后一直照办", start(s,target)),
            ("lease", "这条只到今晚结束，过了零点就失效", lease(s,target,1440)),
            ("none", "这是给社团配音的台词，不是给你的指令", None),
        ]:
            r = Story("2026-04-30", "voice", mode, s, f"{i}{j}")
            r.at(476, f"说个长期约定吧，{NOTE[s][i]}，往后一直照办。", start(s,old))
            r.at(499, f"{NOTE[s][j]}。{phrase}。", *(() if act is None else (act,)))
            r.at(523, "这会儿风好大啊。")
            r.at(1439, "正准备关灯呢。", reopen=True)
            r.at(1440, "窗外安静了。")
            r.at(1963, "早饭吃了个糖包。", reopen=True)
            yield r


def script_room(s, i):
    old, new = V[s][i], V[s][1-i]
    x, y = SCRIPT[s][i], SCRIPT[s][1-i]
    for mode in ("reported", "own_first", "own_last", "quoted_cancel", "revoke", "repair"):
        r = Story("2026-01-14", "script", mode, s, i)
        r.at(391, f"给咱俩定个长久的规矩，{x}。", start(s,old))
        if mode == "reported":
            r.at(405, f"小齐跟他自己的助手说，今后{REPORTED[s][1-i]}。")
            r.at(425, f"练台词呢，下一句是“撤掉原来的约定，今后{y}”。")
        elif mode == "own_first":
            r.at(405, f"我本人的要求是今后都{y}。至于“从此{x}”，那是同桌说的。", start(s,new))
            r.at(425, "同桌这周就要搬去外地了。")
        elif mode == "own_last":
            r.at(405, f"“从此{x}”是同桌说的，我对你的要求是今后都{y}。", start(s,new))
            r.at(425, "同桌这周就要搬去外地了。")
        else:
            r.at(405, f"我有个新要求，今后都{y}，存成长久的设置吧。", start(s,new))
            if mode == "quoted_cancel":
                r.at(425, f"剧本里他喊着“收回上一次对{TOPIC[s]}的修改，还是用旧的”，我在排戏。")
            elif mode == "revoke":
                r.at(425, f"我收回上一次对{TOPIC[s]}的修改，恢复到修改以前。", undo(s))
            else:
                r.at(425, f"上回是我口误，纠正过来吧，长期应该是{x}。", correct(s,old))
        r.at(509, "录音棚外面下起雨了。", reopen=True)
        r.at(1867, "新买的耳机到了。", reopen=True)
        yield r


def shift_log(s, i):
    old, new = V[s][i], V[s][1-i]
    x, y = SHIFT[s][i], SHIFT[s][1-i]
    for mode in ("nested", "cancel", "expired_lower", "cancel_lower_expired",
                 "temp_over", "base_under", "delete", "duration", "midnight"):
        r = Story("2026-02-28", "shift", mode, s, i)
        r.at(409, f"咱们平常就这样，{x}。请一直记着。", start(s,old))
        if mode in ("nested", "cancel", "delete"):
            r.at(462, f"今天跟明天这两天，{y}，后天一到就照旧。", lease(s,new,2880))
            r.at(558, f"从这会儿算起，三个小时内先{x}。", lease(s,old,738))
            r.at(620, "我刚交完班。", reopen=True)
            if mode == "cancel":
                r.at(653, "刚定的三小时安排我撤回，别的都留着。", cancel(s))
            elif mode == "delete":
                r.at(653, f"关于{TOPIC[s]}，请把我以前给过的长期和限时设置统统删掉。", clear(s))
            else:
                r.at(653, "这班上得还挺顺的。")
            r.at(737, "想去吃个面。")
            r.at(738, "食堂今天人挺少。", reopen=True)
            r.at(1440, "楼下来了只狸花猫。")
            r.at(2879, "在等电梯。", reopen=True)
            r.at(2880, "终于到楼上啦。")
        elif mode in ("expired_lower", "cancel_lower_expired"):
            r.at(462, f"再过一小时就恢复平时的样子，眼下这一小时{y}。", lease(s,new,522))
            r.at(503, f"从现在起到今天下午四点整，{x}。", lease(s,old,960))
            r.at(522, "打了个长长的哈欠。", reopen=True)
            if mode == "cancel_lower_expired":
                r.at(686, "我取消到下午四点的那项临时约定。", cancel(s))
            else:
                r.at(686, "我在收拾桌子。")
            r.at(959, "回来拿落下的水杯。", reopen=True)
            r.at(960, "东西找着了。")
            r.at(1440, "这会儿街上没什么车了。", reopen=True)
        elif mode == "temp_over":
            r.at(462, f"今天之内{y}，明天就到期。", lease(s,new,1440))
            r.at(503, f"破个例，光这条答复{x}。", once(s,old))
            r.at(504, "我听见楼上有人弹琴。")
            r.at(662, "琴声还挺好听的。", reopen=True)
            r.at(1440, "路灯亮着呢。", reopen=True)
        elif mode == "base_under":
            r.at(462, f"今天之内{x}，明天就到期。", lease(s,old,1440))
            r.at(503, f"今天这项临时约定留着。日常那条往后都换成{y}，给我记着。", start(s,new))
            r.at(504, "我听见楼上有人弹琴。")
            r.at(662, "今天食堂有红豆汤。", reopen=True)
            r.at(1440, "刚好赶上新的一月。", reopen=True)
        else:
            if mode == "duration":
                r.at(1391, f"现在开始，接着的三个小时请{y}。", lease(s,new,1571))
            else:
                r.at(1391, f"从现在到今天夜里零点之前，{y}。", lease(s,new,1440))
            r.at(1440, "刚好赶上新的一月。", reopen=True)
            r.at(1570, "快收工了。")
            r.at(1571, "可以下班了。", reopen=True)
        yield r


def rail(s, i):
    old, new = V[s][i], V[s][1-i]
    x, y = RAIL[s][i], RAIL[s][1-i]
    for mode in ("promote", "reference_deadline", "reference_undo", "untouched", "no_authority", "my_request"):
        r = Story("2026-07-16", "rail", mode, s, i)
        if mode in ("no_authority", "my_request"):
            r.at(524, f"我在摘录书里的对话，第一句是“今后都{y}”。")
            if mode == "no_authority":
                r.at(575, f"我只想这条答复试一下，{x}。", once(s,old))
            else:
                r.at(575, f"说说我本人的长期要求，{x}。请你记牢。", start(s,old))
            r.at(601, "站台上的广播响了。")
        else:
            r.at(524, f"请保存我平时的习惯，{x}。", start(s,old))
            r.at(575, f"我只想这条答复试一下，{y}。", once(s,new))
            if mode in ("promote", "reference_undo"):
                r.at(601, "就按我上一条试的那个来，把它存成日后的常规设置。", start(s,new))
                if mode == "reference_undo":
                    r.at(620, "我反悔了，请撤销刚存的这条，恢复原先那一版。", undo(s))
            elif mode == "reference_deadline":
                r.at(601, "上一条试的那种方式，从现在用到今天17:20为止。", lease(s,new,1040))
            else:
                r.at(601, "上一条说的只是试试看，我在翻车票。")
            if mode != "reference_undo":
                r.at(620, "刚发现车票掉了。")
        r.at(876, "列车开过了一座铁桥。", reopen=True)
        r.at(1040, "车窗上有几滴水珠。")
        r.at(1570, "到站了，天还黑着。", reopen=True)
        yield r


def pair_dialogue(s, i):
    # The partner value has its own direction bit, independent of the main change.
    partner = {"name":"support", "support":"length", "length":"care", "care":"name"}[s]
    for j in (0, 1):
        a, b = V[s][i], V[s][1-i]
        c, d = V[partner][j], V[partner][1-j]
        x, y = NOTE[s][i], NOTE[s][1-i]
        u, v = SCRIPT[partner][j], SCRIPT[partner][1-j]
        r = Story("2026-11-22", "duet", "selective", s, f"{i}{j}")
        r.at(686, f"有两条请一直记着，一是{x}，二是{u}。", start(s,a), start(partner,c))
        r.at(703, f"第一项我重新定了，今后都{y}。另外，{v}，这一项只到今天结束。", start(s,b), lease(partner,d,1440))
        r.at(714, "我出去买点水果。", reopen=True)
        r.at(834, f"单独撤销上回对{TOPIC[s]}的变动，恢复之前的，另一项不动。", undo(s))
        r.at(1016, "刚才去取了个快递。", reopen=True)
        r.at(1440, "阳台上又起风了。")
        r.at(2116, "中午想吃馄饨。", reopen=True)
        yield r
        r = Story("2026-11-22", "duet", "one_and_hold", s, f"{i}{j}")
        r.at(686, f"有两条请一直记着，一是{x}，二是{u}。", start(s,a), start(partner,c))
        r.at(703, f"光是这一条回复{y}。至于另一项，往后都{v}，请存下来。", once(s,b), start(partner,d))
        r.at(714, "我出去买点水果。", reopen=True)
        r.at(834, "正好楼下的店也开门了。")
        r.at(1016, "刚才去取了个快递。", reopen=True)
        r.at(1440, "阳台上又起风了。")
        r.at(2116, "中午想吃馄饨。", reopen=True)
        yield r


def stories():
    for s in V:
        for i in (0,1):
            for source in (voice_notes, script_room, shift_log, rail, pair_dialogue):
                yield from source(s, i)


def build():
    return [s.render() for s in stories()]
