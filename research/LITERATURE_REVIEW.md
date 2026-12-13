# 长期陪伴中的记忆、授权与主动沉默

**研究判断**　现有证据最支持把「记住了什么」「现在还成立吗」「本轮能用吗」「说出来有帮助吗」分别检验。用户说过某件事，只能支持它曾被说过。对方今天是否仍这样想、是否同意在新情境中提起、怎样回应更有帮助，各自需要新证据。当前工作尚不能证明持续数月的真实关系改善。

本轮在[第一阶段笔记](../research_outputs/echo-continuity/paper_summary.md)基础上追加反证检索。截止 2026-12-13，收录 [94 项比较](RELATED_WORK.md)，其中 49 项有正式期刊、会议或演示论文集记录，1 项有工作坊记录，44 项采用预印本版本。以下分开标明文献报告、本项目实测和待检验假设。精确版本、作者、原始链接、适用条件、实验设计及下一步对照见[逐篇记录](literature/papers.jsonl)。

## 1　先确定什么在演化

设想一个**纯合成**例子。三月用户说周五去排练，四月说演出已结束，五月请求别主动聊剧团，六月又问上次演出前自己担心什么。日期、事实修订与提及权限是三个变量。若五月要求的是删除，六月不应从别处悄悄还原。若只限制主动追问，能否追溯则取决于当前请求和保留范围。把这几项都编码为一条不断改写的「喜欢排练」，以后很难解释错误发生在哪一步。

| 演化对象 | 直接先例 | 对 Echo 的可检验要求 |
|---|---|---|
| 能进入上下文的材料 | [MemGPT](https://arxiv.org/abs/2310.08560v2) 的分层调入与移出，[Generative Agents](https://arxiv.org/abs/2304.03442v2) 的反思与[时近性、相关性、重要性检索](https://github.com/joonspk-research/generative_agents/blob/fe05a71d3e4ed7d10bf68aa4eda6dd995ec070f4/reverie/backend_server/persona/cognitive_modules/retrieve.py#L247-L249) | 取回次数可能强化错误。保留说话人、何时得知、何时发生和原始依据，单独统计无依据的自我强化。 |
| 事实及其关系 | [Mem0](https://arxiv.org/abs/2504.19413v1) 的抽取、更新与图扩展，[Zep §2.2.3](https://arxiv.org/abs/2501.13956v1) 的事件时间和记录时间，[双过程记忆](https://aclanthology.org/2026.findings-emnlp.1918/) 的线上修订与离线归纳 | 改写会跨轮混合来源。更正后检测旧摘要、索引和排队任务是否会重新写回失效信息。 |
| 暂时情绪与稳定偏好 | [MemoryBank](https://doi.org/10.1609/aaai.v38i17.29946) 的遗忘、强化和画像，[个人与事实双通路](https://aclanthology.org/2026.findings-emnlp.1142/) 对失效心理判断的清理，[HyperTrace](https://aclanthology.org/2026.findings-emnlp.1038/) 的竞争解释 | 不把某次情绪固化成性格。保留「用户明确说」「系统推测」「目前不明」的区别，在时间推进和用户否认后重测。 |
| 系统的算法 | [MemEvolve](https://proceedings.mlr.press/v306/zhang26fa.html) 改变编码、存储、检索和管理模块 | 跨任务寻找更好的程序与单个用户的记忆修正分别计成本。固定测试人员，避免把测试结果反复喂入架构搜索。 |

**A-Mem 的关键证据。** [NeurIPS 2025 论文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/19909c36f51abc4856b4560aff3d36d6-Abstract-Conference.html)的[阅读版表 3](https://arxiv.org/pdf/2502.12110v11)在 GPT-4o-mini 下比较去掉链接与演化、只保留链接、两者均用。多跳 F1 依次为 9.65、21.35、27.02，时间题为 24.55、31.24、45.85。该对照显示有链接时加入演化的变化。缺少独立启用演化的一格，无法分离两者的完整交互。[作者代码的写入入口](https://github.com/agiresearch/A-mem/blob/ceffb860f0712bbae97b184d440df62bc910ca8d/agentic_memory/memory_system.py#L233)先建卡再定位相关记忆，[邻居处理](https://github.com/agiresearch/A-mem/blob/ceffb860f0712bbae97b184d440df62bc910ca8d/agentic_memory/memory_system.py#L590-L708)会改变关系及描述。本项目需同时做冻结旧文、冻结边和原句直取，监测同主题不同人物的污染。[本地移植记录](AMEM.md)另列与作者配置的差异。

**系统级演化的代价。** [MemEvolve 的 ICML 2026 版本](https://proceedings.mlr.press/v306/zhang26fa.html)和[预印本表 3](https://arxiv.org/html/2512.18746v1)应区分引用。预印本报告 Flash-Searcher 在 GAIA 上从无记忆的 69.09 到 73.33，平均延迟从 505.46 秒到 693.33 秒。[演化程序](https://github.com/bingreeky/MemEvolve/blob/6035d5659d7a092dbfa6a87b1a32a3cee652ba54/Flash-Searcher-main/MemEvolve/core/auto_evolver.py#L171)与[外层循环](https://github.com/bingreeky/MemEvolve/blob/6035d5659d7a092dbfa6a87b1a32a3cee652ba54/Flash-Searcher-main/MemEvolve/core/auto_evolver.py#L788)提供架构搜索的实现线索。跨任务外推值得测试，这组时延和准确率不宜套到陪伴聊天。[Agentic LongLive](https://arxiv.org/abs/2611.34907v1)及其[官方说明](https://github.com/NVlabs/LongLive/blob/f17d764fa477d70f1f2b36ac3716110112541254/Agentic-LongLive/README.md)针对长视频异步生成，可借鉴读写解耦。对话端还要测试旧任务与刚发生的撤回竞争，视频连续性指标不能替代这项检验。

**反馈学习已有充分先例。** [MemRL](https://arxiv.org/abs/2601.03192v2)用执行反馈重估经验，[上下文老虎机](https://aclanthology.org/2026.acl-long.1467/)优化档案选择，[HabitusMem](https://arxiv.org/abs/2611.25855v1)维护有适用范围的信念。给关联加权本身难以构成新贡献。更有辨识力的实验是固定原始证据，只改变对特定关联的肯定、纠正或撤回，比较直接修改单条、整个主题降权、只撤销该关联及其可追溯派生物。无反馈、礼貌应答和频繁打开应用均不应充当明确同意。若未实际收集独立反馈，只能报告模拟干预效果。

## 2　R02 的竞争对手已经能处理哪些冲突

[MemFSM](https://aclanthology.org/2026.emnlp-main.260/) 已把生命周期有效性与历史问题的可见性分开。[CoMMA](https://aclanthology.org/2026.aacl-long.88/)在读取时处理冲突，作者报告在 LongMemEval-Oracle 的 500 题上 EM 29.8、F1 48.8，全文对照为 28.4、44.7。[REALM 2026 的过滤研究](https://aclanthology.org/2026.realm-1.16/)指出误删关键证据的代价，在另一个基准上的迁移增益区间跨零。[MemConflict](https://arxiv.org/abs/2605.20926v1)区分问句、距离和隐性冲突，[TANGLE](https://arxiv.org/abs/2608.13921v1)进一步要求对无法唯一化解的分歧采取合适行动。保留历史、过滤过期项、让模型拒答都已有先例。

[本项目对 ValidMem 的独立复算](literature/VALIDMEM_AUDIT.md)从作者归档恢复了主表全部 30 个百分数、60 个计数。基础 A 答对 312/466，联合有效性 D 答对 363/466，附加路由 E 为 358/466。A 与 D 分别取全了 397/397 和 345/397 道非空题的必要来源。八个归档生成器中，D 相对 A 的平均分差为 +14.38 个百分点，其中约 48% 的净差来自 69 道空正证据题。丢失必要来源的 52 题上平均差为 −15.14 个百分点，按题区间跨零。该分层使用检索后的观测，存在选择偏差。这里重算的是**作者缓存**，没有重新调用其读者与裁判。E 的部分来源为代理值，附录表 10 的 E 分拆未能由同一主表缓存完全还原，已保留两种敏感性结果。

[登记的 R02 与 R02C](EXPERIMENT_REGISTRY.md)只问一个窄问题。若最高相关的旧记录已经失效，能否优先在其修订链寻找可用新值，链内无解时留空，避免把另一件事补上来？这会在首名所属话题错误时放大漏答。需与同一资格规则下的全池补位、首名失效即停、一步回查、合并全部有边记录进行对照。若只有一个非平凡链，图连接和简单的有边标志可能给出同一结果。增加多条竞争链可诊断差异，但属于已见数据的压力测试。给定正确链接也不能证明算法会从自然话语自动建对链接。

**“把冲突质量转向未知”也有先例。** [Yager 1987](https://doi.org/10.1016/0020-0255(87)90007-7)提供相关理论背景，[EvidentialRAG 预印本 §3.4](https://arxiv.org/abs/2607.10491v1)式 7–11 明确把部分冲突质量分配给全体可能性。自行推导一个实现边界，若两份证据各将单位质量赋给不同的单一结论，冲突量为 1，联合无知量为 0，所有非冲突项为 0。按式 11 的零分母分支和式 10，输出总质量等于转移系数 λ，λ 小于 1 时尚需额外约定。这里只检验公式极限，未验证作者的估计器会实际生成此输入。R02 的离散选择也没有给出概率校准，不能把排序器分值直接称为后验概率。

## 3　证据成组有用，怎样排除假象

[NAACL 2021 联合候选](https://aclanthology.org/2021.naacl-main.363/)、[EMNLP 2023 COMBO](https://aclanthology.org/2023.emnlp-main.286/)、[IJCNLP-AACL 2025 上下文效用](https://aclanthology.org/2025.ijcnlp-short.37/)已经覆盖句组、匹配和条件贡献。[Pair-ID](https://arxiv.org/abs/2608.08944v2)有配对干预和长度控制，[QUBO 证据选择](https://arxiv.org/abs/2607.12334v1)已有单点和成对项，[QEMem](https://arxiv.org/abs/2610.22668v1)直接考察证据充分性。局部四格差分不等于对全部背景求平均的 [Shapley–Taylor 交互量](https://proceedings.mlr.press/v119/sundararajan20a.html)。

[R04 的独立推导、脚本和反例](literature/R04_PRIOR_ART.md)表明，真实双条 P、两个单替换 U 与 V、双替换 W 的普通二阶差为 D=P−U−V+W。拟议截断仅在 D>0 且 W>min(U,V) 时改变正二阶差。14,641 个十分位网格点中有 3,740 个正奖励，含 825 个真实组仍弱于双替换的案例。另有 832 个严格加性的原始分数组合，经 sigmoid 变换出现 240 个正奖励。**这些是构造输入的逻辑检查，不能换算成真实错误率。** 由此追加 R04S 检查原始尺度、替身优势和随机移位。若相同候选扩展后的单点评分即可取得收益，应放弃为配对公式主张独立贡献。

## 4　允许读取、允许提及与允许保留

[情境完整性理论](https://digitalcommons.law.uw.edu/wlr/vol79/iss1/10/)把信息传递置于具体关系和场景中。[CIMemories](https://arxiv.org/abs/2511.14937v1)交叉改变任务和个人属性，[PiSAs](https://arxiv.org/abs/2607.05318v2)区分任务适用性与可访问主体，[Fides](https://arxiv.org/abs/2505.23643v2)在规划中约束信息流。因此，把权限分层本身作为原创难以成立。针对 [R06](EXPERIMENT_REGISTRY.md)，更严格的检验是只改变禁止使用的那段历史，保持当前问句和允许的偏好恒定，分别核对生成、改稿与审查阶段的实际输入。散列相同仅能支持所测载荷相同，未覆盖工具、日志、缓存、时间侧信道或模型已有知识。

[MemCtrl](https://arxiv.org/abs/2612.16892v1)区分本轮不记、忘掉过去与暂时不提。[Bemula](https://arxiv.org/abs/2610.18052v1)在 50 组对话、135 项请求、1,742 个问题上检验记住后再撤回，还检查无关事实和新值。[Revoked but Still Authoritative](https://arxiv.org/abs/2609.08258v2)指出旧证据仍可能压过新值。检验时应同时保留四个负控，即从未保存、已保存但不可说、另一人的同类信息、撤回后重新明确提供的新值。若任务是撤销一次错误修订，需要检查恢复到哪个有效版本。若用户要求删除整个事实，恢复旧版本本身就会违反请求。

[OP-Bench](https://aclanthology.org/2026.emnlp-main.1168/)把无关提起、重复与迎合纳入评估。[HUSH-Bench v2 表 2](https://arxiv.org/abs/2606.06055v2)中 Qwen3.5-9B 的 UIS 从无记忆 0.1 到全文 82.2，越低越好。该数字来自论文，当前核对的版本将数据发布列为接收后的计划。[Disclosure Begets Disclosure](https://arxiv.org/abs/2610.28315v2)还讨论模拟对话中主动暴露与下一轮披露的循环。即使未直接复述，也应测是否以敏感事实为前提提出追问。[前瞻记忆研究](https://arxiv.org/abs/2611.05731v1)提供延迟任务线索，仍需额外定义用户主动委托、取消、沉默和重试成本。

## 5　共情和关系质量如何验证

[SupportPlay](https://doi.org/10.1145/3701716.3715200)是 WWW Companion 2025 演示论文。[团队介绍](https://hlt.hitsz.edu.cn/info/1001/1587.htm)提到多智能体模拟经验与实际用户的个体记忆。[仓库的通用临时记忆](https://github.com/SenticNet/SupportPlay/blob/3fbd86ac8542a6c1f9cc139b60517d1e7f17518f/src/agentscope/memory/temporary_memory.py)能定位增删、导入导出和相似检索，但这一文件不足以确认论文全部长期策略。[ESConv 原论文表 2](https://aclanthology.org/2021.acl-long.269/)为 1,053 段对话，[作者仓库后续说明](https://github.com/thu-coai/Emotional-Support-Conversation/blob/f262d062ad74cb39b17ea476facc81568ddcba24/README.md)为 1,300 段，使用前须注明版本。策略匹配、求助者自评和机器人长期帮助是不同终点。[本项目的 ESConv 处理范围](ESCONV.md)单列。

[ENPMR-Bench](https://aclanthology.org/2026.findings-acl.2080/)提示真实检索质量会限制共情表现，[The Personalization Trap](https://aclanthology.org/2026.acl-short.43/)显示更换画像就可能扰动情绪判断。跨月应检验同一句「又开始了」在两段不同、允许读取的经历下是否能正确消歧。时间接近只支持先后关系，系统不应替用户断定情绪成因。一个有效的负控是交换不相关属性，同时保持当下表达与明确支持偏好不变。再检查仅监听、允许建议、禁止提问三种条件是否真的产生合适差异。

[ESC-Judge](https://aclanthology.org/2025.emnlp-main.811/)报告三阶段与专业标注者匹配 85%、83%、86%。[CoNLL 2026 的共情评审研究](https://aclanthology.org/2026.conll-main.21/)使用 1,000 位参与者、2,000 个对话提示，发现人类和模型评审均可能偏好本群体生成的回应。因此保留自动规则的硬性错误与盲评的自然性两条线，平衡候选位置和长度，独立记录裁判分歧。没有人工盲评时，只能报告可测代理。

[PAIR](https://arxiv.org/abs/2609.16344v2)的 19 人、14 天、1,093 次会话以及[ICMI 2026 的关系转折研究](https://doi.org/10.1145/3776574.3831135)的 24 人各 10 次交互表明，可以反复测量自报情绪和被记住的感受。[四周 981 人研究](https://arxiv.org/abs/2503.17473v2)未发现随机分配条件的显著效果，较高自发使用量与较差指标的相关性没有确定因果方向。[迎合研究](https://arxiv.org/abs/2605.07912v3)及[关系过度依赖研究](https://arxiv.org/abs/2611.25734v1)进一步提醒，满意、依赖和真实生活中的自主性可能不一致。必须允许无理由退出、减少提醒及拒绝披露，不应将黏性或对话长度设为单一优化目标。

## 6　公开基准带来的三项约束

[LongMemEval](https://openreview.net/notes/edits/attachment?id=YGNRlp84gt&name=pdf)便于拆开索引、检索和阅读，Oracle 条件已大幅缩小干扰空间。[LoCoMo](https://aclanthology.org/2024.acl-long.747/)有跨会话对话与原始证据，但同一篇轨迹下很多题相关。要按整篇或人物重抽，配齐说话人、可见历史、候选数、token 和阅读器。对完整开源系统另报默认配置及成本。各数据版本、许可和可用部分见[数据来源](DATA_SOURCES.md)。

1. **选择题有强捷径。** [PersonaMem-v1 的本地实测](../experiments/personamem/README.md)覆盖 589 题、每题三种条件、两个同系列本地模型，共 3,534 次受限生成。BGE 比 BM25 在小模型多答对 15 题，大模型多答对 9 题，均未达到预设的超过三个百分点且区间下界为正。无须看问题的「选择最长项」已有 304/589。大模型 BGE 为 329/589，对最长项的差区间仍跨零。不能从答对率直接归因到记忆。
2. **能评多少就报告多少。** [PersonaMem-v2 的开发投影](../experiments/personamem/PM2_SPLIT.md)有 50 人、1,246 题。727 道个人偏好题可唯一对齐，270 道撤回题中 268 道可同时定位原句和撤回句，另 112 道敏感题无法据此唯一定位。撤回本身可能重述旧值。应分别计检索、生成和存储层，不能将无法定位记为安全。此处不使用另外 150 人选择策略。
3. **命中不代表答得出。** [ES-MemEval 的公开合成部分](../experiments/esmemeval/README.md)排除原始种子和非求助者话语。开发 6 人 333 题，其中 67 题标为拒答，266 道可答题仅 84 道的标注全部可见。BGE 取五条命中任意证据 125 题，取全仅 17 题。按[分数预测诊断](literature/esmemeval/QPP_RESULTS.md)，BGE 的最高分、五条分差和 LSMV 对题型可答性的 AUC 依次为 .629、.349、.378，限定在可答题判断是否会命中证据则为 .623、.692、.700。一个目标上的置信信号不能直接充当另一个目标的拒答开关。其余 12 人不参与这项开发分析。

## 7　审稿时应当保留的失败条件

- 若同链优势被简单一步回查解释，保留简单法。若删去错误版本后连同他人的事实也消失，撤回任务仍失败。
- 若局部配对只改变分数、没有改变入选证据，或改了证据却使实际阅读器更差，不应声称改善长期理解。
- 若主动关怀在可帮助的样本中表现好，却增加被拒绝后的重复打扰，应分组报告两类错误，并与始终沉默的对照同时比较。
- 若禁止材料不能影响受检载荷，却仍出现在重建索引、离线摘要或实际送达内容中，不能据提示隔离宣称端到端隐私。
- 当前最有潜力的工作是**在同一批问题内同时测清更新、未授权使用与漏掉必要支持的代价**。这仍是研究假设。没有独立人群和多月自愿随访，就不应声称改善了长期关系。

## 检索与维护说明

本轮沿原始论文和官方仓库追索，检索词覆盖 memory evolution、temporal validity、revocation、contextual integrity、selective QA、evidence interaction、counterfactual retrieval、proactive support、longitudinal human–AI interaction 与 judge bias。通过 ACL Anthology、PMLR、NeurIPS、OpenReview、arXiv、Crossref、GitHub、Zenodo 与 Hugging Face 交叉核对。按能否推翻当前主张选择深读对象，未预注册全库检索及排除流程，覆盖面不等同于系统综述。矩阵里「前提」「局限」「下一步」含本项目的解释，作者结果按所列版本归属。

部分出版方全文受限。SupportPlay 的 ACM 页面返回 403，使用出版元数据、作者机构说明与固定代码，不推断未读表格。Yager 的原刊按元数据与可见摘要定位，具体公式取自可读的 EvidentialRAG。[OP-Bench 仓库](https://github.com/yulinlp/OP-Bench/blob/44e7d0e526152997b04208218a8ad7362174dae4/README.md)的上游条款另有限定，本轮未运行该基准。ES-MemEval 的数据许可由[发布档案](https://doi.org/10.5281/zenodo.18338564)单独核实。未把[已经撤回的 SG²RAG](https://arxiv.org/abs/2610.15285v2)或仅有未来会议线索的条目作有效证据。

在仓库根目录运行下列命令。第一条离线检查记录和比较表一致性，第二条在核验并更新逐篇记录后重建比较表。脚本检查格式和版本约束，不能代替重读论文。

~~~sh
python -B research/literature/catalog.py
python -B research/literature/catalog.py --write
~~~
