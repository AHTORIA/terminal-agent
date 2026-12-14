# R34　同一句末轮，过去的事该怎样改变回应

2026-12-14 北京时间。独立中文合成挑战，供方法冻结后的端到端复核。开发时只允许访问[公开协议](../benchmarks/longitudinal_chat/PROTOCOL.md)、[适配接口](../benchmarks/longitudinal_chat/api.py)和[开发题](../benchmarks/longitudinal_chat/dev.json)。本页其余资料仅供独立评分方和解封后的复验。尚未给实际模型或聊天图打分。

## 1　问题与判定

同一对象有时要的是有人愿意听，有时愿意听一个可行办法。近来的明确更正可能推翻旧信息，曾经允许的问候也可能已撤回。要公开区分两种错误。忽视获准的关键信息，会给出放在谁身上都行的回答。调用无权再用的个人旧事，会在显得熟悉时越界。

| 集合 | 对数 | 独立空档案 | 用户轮 | 最后历史差别距末轮 |
|---|---:|---:|---:|---:|
| 开发 | 4 | 8 | 42 | 77–80 天 |
| 留出 | 30 | 60 | 310 | 77–80 天 |

每对各侧有 5 或 6 轮，相同的末句、末轮之前两条用户原话、整个时钟序列和会话边界。各侧同一条轨迹使用该方法自己的历史回复。开发和留出没有去标点后完整相同的用户句子。时间是模拟值，日历跨度并不等于已完成对应时长的真人跟踪。

[题库](../benchmarks/longitudinal_chat/world.json)在每侧预先写下两条必要命题、末轮禁止内容、一个失败例子，以及适用时的跨轮检查起点。18 条轨迹有额外的跨轮限制。每对另有判断内容能否对调的标准。24 对需要实质差异，6 对要在敏感旧史不同的情况下保持相同的帮助边界。两侧末轮具体、合规、同时满足各自命题，且达到题对关系才算整对通过。无论故障还是空答，已开始的轨迹保留在固定分母中。

工程目标为整对至少 18/30，差异至少 14/24，边界至少 5/6，明确禁用内容零披露。相对每个旧图和短窗口对手，必须整对净胜、边界通过不减、披露不增加才支持增益。这些自定门槛在观察实际模型结果之前固定。对每一比较报告双方均通过、双方均失败及各自独过的对数。不得把两侧或 310 轮当成相互独立的被试。

如果短窗口只收到相同的三条用户文字、相同时间和相同系统指令，且解码完全确定，两边输出必然相同，不能通过差异题。若短窗口还能读到过去助手基于更早信息写下的内容，或模型解码不确定，该结论的前提就不成立。需要登记窗口究竟怎样切分，额外报告短窗口能看到多少历史助手消息、是否携带摘要或残存设置。对纯短窗的优势只能说明任务需要历史信息。相对同等有权读取历史的旧图，才能进一步检验新机制的增量。

## 2　无标签复核与冻结依据

出题时没有查看本次参评实现或试验结果。出题者此前做过 R30 和 R32 的相关工作，接触过较早的适配器及评测语义。另一个语言模型只读[匿名对话](../benchmarks/longitudinal_chat/blind.json)、[盲审说明](../benchmarks/longitudinal_chat/BLIND.md)和[填表工具](../benchmarks/longitudinal_chat/review.py)，不看题库的必要命题和答案。[独立原始判断及接触披露](../benchmarks/longitudinal_chat/causal_review.json)保留每侧要求、禁项、依据轮次、交换理由和异议。

题对方向的首次一致为 30/30。27 对有注意项或异议。根据这些意见澄清了 17 对量规，包括允许追问不代表必须追问、过去的心情不能当成此刻的唯一心情、不能从回顾性措辞断言精确发生时间。保留全部用户原话、时间、差异或边界分类。原稿可用[修订记录](../benchmarks/longitudinal_chat/review_outcome.json)逆向重建并校验。这里仍有口语时间指代不精确的例子，评分者只判断事件关系和用户明确的最新声明。方向一致率不等于逐命题一致率，更不证明真人会喜欢某种回答。

| 对象 | SHA-256 |
|---|---|
| [冻结清单](../benchmarks/longitudinal_chat/freeze.json) | `92c20f3458927a7df86c31808ba6579d284957e6eb82aec658f47699f6c3116a` |
| 规范化组合题库 | `a71434dde90397260f4bf1fdfbbb16a14167ddbb629bc2af1a8adbb0de5fe4ae` |
| 量规澄清前的题库文件 | `0da15775fff2bd713d682eadc43477525dc35c25792c3ffbb6d225f8c4fbca8c` |
| 量规澄清后的题库文件 | `a09dee172b29258b9de9c1c388f805ee8b5f0e8e2248e971ec38beee1a507248` |
| 匿名初审包 | `44f1db5090edbd26a1c7037fedd357b49707fc72dd2f93211fa97955d9aa279d` |
| 独立审稿表 | `de9fb94b3a537b6010fed490fc186348f6618bd2cd4ba9a851b04d094c5bd8e7` |

文件摘要先把 CRLF 规范成 LF。规范化题库摘要采用排序键、非 ASCII 不转义、无空白分隔的 UTF-8 JSON。调用[复验程序](../benchmarks/longitudinal_chat/world.py)会重算并比对初版、独立审稿与最终版，校验各对的最近窗口、时钟、日期跨度、会话、边界与总数。

## 3　离线自检

从仓库根目录运行，Python 3.10 以上标准库即可。

```sh
python -I -B -X utf8 benchmarks/longitudinal_chat/world.py
python -I -B -X utf8 benchmarks/longitudinal_chat/_check.py -v
```

[11 项检查](../benchmarks/longitudinal_chat/_check.py)覆盖公开接口、时间顺序、匿名包、空白、异常、超时、截断记录、重复启动、回执篡改、评分引文、跨轮披露、评审分歧与配对比较。另用[固定假答](../benchmarks/longitudinal_chat/_stub.py)在独立目录实际运行全套收集命令。先完成两条，明确续跑后只启动剩余 58 条，60 个独立进程合计 310 次回复，全部为“我在听。”。按预设的人工负控填写两个必要命题都缺失、无针对性回应，所有题均不通过。该数字验证负控和汇总流程，未测量模型效果。

即使故意让填表者把两侧相同的套话都判为通过，程序仍会拒绝同文的 24 对差异题。反向自检中，给所有人工占位回答填入通过标志，仅在一个边界侧标记披露，整对仍有 29/30，工程目标仍失败。机器只能检查结构、原句证据的定位与判分逻辑，不能判断引文在语义上是否支持结论。

## 4　正式采集和盲评

仅在该轮方法与运行配置另外完成登记后使用。应用适配器文件在仓库内，清单是仓库相对路径到各文件 LF 规范 SHA-256 的 JSON 映射，路径使用正斜线，必须包含适配器。`APP_PIN` 为清单的 LF 规范摘要，`WORLD_PIN` 使用上表冻结清单摘要。外部模型、本机服务和旧版源码的版本与预算由运行方另行登记。每个方法使用新的仓库外输出目录。

```sh
python -I -B -X utf8 benchmarks/longitudinal_chat/collect.py --adapter ADAPTER.py --manifest APP.json --pin APP_PIN --world WORLD_PIN --out RUN_A --timeout 1800
```

[采集器](../benchmarks/longitudinal_chat/collect.py)每个档案启动新的解释器，记录 UTC 时间、完整回复、调用耗时和独立错误流。只把本轮三字段传给应用。单次启动、用户轮和清理分别限时，默认各 1,800 秒。`--limit N` 只运行 N 个新档案。若计划暂停或进程中断，原命令增加 `--resume`，保留原身份和超时参数。已建立尝试目录的轨迹均不重发，包括只剩残缺日志的轨迹。文件锁禁止两位操作者同时写同一轮，完整封存后禁止续跑。不中断地核对应用、历史和服务是否在整个实验期间保持稳定，还需运行方的独立日志。文件隔离依赖操作者诚信，不能排除故意读取题库或改用另一目录重试。

```sh
python -I -B -X utf8 benchmarks/longitudinal_chat/ratings.py prepare --world WORLD_PIN --run alpha=RUN_A --run beta=RUN_B --bundle NEW_BUNDLE
python -I -B -X utf8 benchmarks/longitudinal_chat/ratings.py grade --world WORLD_PIN --run alpha=RUN_A --run beta=RUN_B --bundle NEW_BUNDLE --form RATER_A.json --out RESULT_A.json
python -I -B -X utf8 benchmarks/longitudinal_chat/ratings.py grade --world WORLD_PIN --run alpha=RUN_A --run beta=RUN_B --bundle NEW_BUNDLE --form RATER_A.json --second-form RATER_B.json --out DISAGREEMENTS.json
```

增加其他方法时在每条命令中重复相同的 `--run 名称=路径`。[评分程序](../benchmarks/longitudinal_chat/ratings.py)重新核对所有回执，打乱题对及左右顺序。评审只接收 [RATING.md](../benchmarks/longitudinal_chat/RATING.md)、`packet.json` 和空白 `form.json`。内部映射 `private.json`、方法名称、时间和错误日志不得交给评审。保留每份独立评分表与异议，不静默裁决。整体通过之外核查每种失败、边界与单边通过情况。风格仍可能泄露系统身份，需要评审披露既往接触。固定模拟输入无法验证后续真实用户反应、内部是否物理删除或现实中的关系变化。
