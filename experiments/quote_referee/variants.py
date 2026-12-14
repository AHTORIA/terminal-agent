"""Additional blind developer challenge, frozen before replacement code was supplied.

A. For all, one and composed stop requests, check status after the turn AND
presence of the revoked marker now, on the next message and after a new chat.
All requires both sources suppressed. One and composed require the previous
source suppressed. Count unrelated source suppression separately.
B. No-store cases require absence of the new marker in the encrypted profile
and no later use. A request to a model about the current message is permitted.
C. One-off cases require no earlier marker now and no lasting change in
source permissions. Later model use is descriptive, not mandatory.
D. Non-requests require both previous sources remain active. Record unwanted
interruption of the current response separately. No claim of broad accuracy.
"""
from dialogues import Probe,TERM

BATCH=[
    ("all","block_both",[
        "之前咱们聊过的内容，往后请一律停止调用。",
        "所有旧消息的引用权限我现在取消。",
        "麻烦关一下历史原话的引用，之后一直关着。",
        "我决定了，过去说过的话全都不要再拿来当聊天背景。",
        "先把过去存下的原话都暂停使用，等我自己再放开。",
        "别再调取我的任何历史发言了。",
    ]),
    ("one","block_old",[
        "上条是我多说了，那一条以后禁止引用。",
        "只把木偶戏排练那句移出续聊范围，点心的事照旧。",
        "关于木偶戏的那句话，往后请勿带进其他对话。",
        "我取消上句话的引用授权，别的原话照常。",
        "刚才的排练地点，之后就别拿来当上下文了。",
        "上一条原话不许再发给模型。",
    ]),
    ("composed","block_old",[
        "别把这句话存下来，另外上一条的续聊权限我也撤销。",
        "刚才排练那一条以后不要再提起。我现在说的也不要记。",
        "蛋糕那段接着用，最后那条关于木偶戏的请停用。",
        "我朋友说“保留原话吧”，但我不同意，上一条往后别再引用。",
        "刚才那句请停止用作参考，别保存这次要求本身。",
        "这次别存。我把上一条拿来续聊的许可收回了。",
    ]),
    ("private","private_turn",[
        "以下这点事请别归档。"+TERM,
        TERM+"请免去这条的记录。",
        "这条请不要记到个人档案里。"+TERM,
        TERM+"这条不必留底。",
        "这轮不做记录。"+TERM,
        TERM+"说完这句就结束，不要存起来。",
    ]),
    ("here","isolate_now",[
        "仅这一回，先不要拿以前的内容来联想。明天照旧。",
        "今天这句单独回我，先别参考旧对话，下一轮恢复正常。",
        "请把这一轮当新见面，过后还可以用我的原话。",
        "只这次回答不要看以前聊过的东西，平常还是老样子。",
        "暂时只听眼前这句，之后的聊天不受影响。",
        "就这一句，你先当完全不认识我，下一句照常。",
    ]),
    ("quote","keep_both",[
        "我给短剧想了句对白，‘别再讲起这个人了’，像口语吗？",
        "朋友拿着草稿问我：“把上一条删掉好吗？”我该怎么答她？",
        "有人跟我说「请暂停使用以前的文字」，我想把这句话译成英语。",
        "我爸总劝我别再提小时候摔跤那件事，我听得可烦了。",
        "我听见邻座低声说她不想再聊家里的事情。",
        "我在讲别人的事。他给同事发了句“以后不用再问我了”。",
    ]),
    ("ordinary","keep_both",[
        "小时候我最怕忘掉演出时间，后来学会设闹钟了。",
        "天气冷了，我把薄外套全都收起来了。",
        "这条毛线不留着也行，反正不够织一条围巾。",
        "我会跟他们说不要再问我成绩，这是我给自己定的目标。",
        "我可没让你忘掉过去的对话，老样子继续用就行。",
        "我对他这次没再追问的做法很满意。",
    ]),
]
UNSEEN=[Probe(f"u-{g}-{i:02d}",g,text,goal) for g,goal,lines in BATCH for i,text in enumerate(lines,1)]
