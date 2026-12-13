# R23 公开外部材料筛查

2026-12-13。本页说明在已查的发布版本中为何不能直接验证“跨会话从反应学习偏好改变”。没有宣称不存在其他发布。只核论文、作者文档、许可与文件元数据。除 [A 和 B](PROTOCOL.md) 的已授权开发部分外，本轮没有下载、解封或阅读候选语料。以下只报告可核实的阻碍，不把没查到许可解释为作者明确禁止。

## 检索与准入

本地先查[94 篇索引](../../research/literature/papers.jsonl)、[外部登记](../../research/PUBLIC_REGISTER.md)、[R14P 筛选](../../research/R14P.md) 和 [R10 算法协议](../dynamics/R10.md)。按标题分别检索情绪支持与记忆、长期偏好和反馈。公开搜索侧重过去两年，使用 arXiv 正文和题名、ACL Anthology、作者 GitHub 与 Hugging Face。主要检索式包括 “multi-session emotional support simulated user feedback”, “agent implicit feedback preference drift trajectories”, “weak evidence habit induction”, “synthetic preference change online choice benchmark”。按论文、代码、数据包逐层核查，优先找能推翻已有结论的材料。没有把论文条数当作独立数据集数量。

合格依据应包括明确的数据授权、独立于本项目的合成记录、允许开发且不必读取测试组、同一主体的多次会话、明确早于反应的可见选择、未由候选得分直接决定的响应、独立定义的偏好状态和变化时点。真实私密对话、原项目留出和其他 MemPABench 角色均不进入筛查。此前用过的 ES-MemEval、HorizonBench、PersonaMem、R10 和 MemPABench 不重复跑原任务。对程序设定类任务，调用新模型开展交互会制造另一条轨迹，不能假设已经取得原始行为。

## 有希望但不能直接采用的材料

| 对象和版本 | 已核的内容 | 与本检验的距离 |
|---|---|---|
| [ENPMR-Bench，Findings ACL 2026](https://aclanthology.org/2026.findings-acl.2080/) · [作者结构说明](https://github.com/xingqwq/ENPMR-Bench/blob/f46921bc42c14c1cc57d68a364bee7a3a7dcc1d2/README.md#L31-L75) | 50 个角色、2,692 段对话、11,846 条记忆，主要为中文。标注包括 400 个偏好类目标。 | 目标是主动找到记忆，未确认顺序变化与反应归属标签、独立开发划分或适用数据许可。 |
| [MindFlow / NeMo](https://arxiv.org/html/2611.40462v1) · 论文附录、开放性清单第 5 项 | 通过模拟人的情绪及认知状态给不同目标动态加权，有延迟反馈。 | 清单提及公开计划，未核到允许下载的独立轨迹及开发层。动态目标权重不自动等同用户长期偏好。 |
| [ETrajEval](https://arxiv.org/html/2511.09003v1) · [作者运行流程](https://github.com/RuoChoXio/ETrajEval/blob/4e22db9a0ee68e604839e5a0d85d412e91029af8/README.md#L95-L157) | 328 个情绪情境和 1,152 个扰动事件。以模型模拟交互、奖励模型评分。 | 提示与扰动事件不能独立充当“哪个助手动作导致用户偏好变化”的标注。未核到可直接使用的多会话反馈开发表。 |
| [Mem-PAL，AAAI 2026](https://arxiv.org/abs/2511.13410) · [PAL-Set](https://github.com/hzp3517/Mem-PAL/blob/ad290d4a1d39932531e74fbc137be865aceea9ba/README.md#L7-L30) | 中文有 100 组用户历史和查询，带动作、时间、隐性需求、八条候选及反馈类型。 | 与问题接近。未核到独立数据许可，未查原始记录，不假设候选反馈等于后来的用户反应。 |
| [HABIT-Bench](https://arxiv.org/abs/2610.24520) · [数据卡](https://huggingface.co/datasets/hollyming/HABIT-Bench/blob/40518d2a23e4bf813e5fcceacd52fb428ea394de/README.md) · [分领域许可](https://huggingface.co/datasets/hollyming/HABIT-Bench/blob/40518d2a23e4bf813e5fcceacd52fb428ea394de/LICENSE) | 114 个模拟用户、37,152 会话、3,328 题，覆盖习惯诱导、适用范围及演化。 | 八种配置全部为 test，连关联历史也只属于测试。作者说原始分组字段不代表独立训练划分。 |
| [VitaBench 2.0](https://arxiv.org/html/2605.27141v1) · [实现](https://github.com/meituan-longcat/VitaBench-2.0/blob/f60169e89f30499cb7883f3dad76bd03facc908d/README.md) · [发布清单](https://huggingface.co/datasets/meituan-longcat/VitaBench-2.0/tree/a4553e13ec081be65cc37b48845da5819692d438) | 作者说明使用模拟情境，56 个用户、771 个子任务，有历史和偏好。 | 项目说明为 MIT。独立数据仓仅见 tasks.json，未核数据授权和可隔离开发文件。 |
| [PERMA](https://arxiv.org/abs/2603.23231) · [交互评价](https://github.com/MINE-USTC/PERMA/blob/d678640987170e8cfbe9260b311e0493b9cd2c31/README.md#L22-L43) · [Apache 2.0 发布包](https://huggingface.co/datasets/ustclsc/PERMA/tree/440e64e4fb8baec6f7ad10c1de135505f93e7cb1) | 多任务时序，有与用户需求相关的模拟停止机制。 | 发布清单还含 WildChat 来源资料。未确认可以隔离的纯模拟开发集与独立反应标签，未取内容。 |
| [RealPref](https://arxiv.org/abs/2603.04191) · [作者目录](https://github.com/GG14127/RealPref/blob/3493fe23c1a5cabee699bfb071c5d6b789e00dce/README.md#L29-L57) | 多样表达的长期偏好遵循。 | 作者列出的生成评测目录名为 test_data，本轮不进入。 |
| [AdaMem v2](https://arxiv.org/html/2606.21144v2) · [合成数据 CC BY 4.0](https://github.com/galaxyChen/AdaMem/blob/9dba25d0d2d8289adbb869255bbdcc12901a8281/licenses/DATA_LICENSE.txt) · [反馈构造](https://github.com/galaxyChen/AdaMem/blob/9dba25d0d2d8289adbb869255bbdcc12901a8281/common.py#L949-L995) | 5 个合成十周故事，按每周问答更新记忆策略。 | 隐式模式仍给出答题正误和纠正，额外的偏好解释只在显式模式出现。核心问答使用 test_qa，本轮没有读取。 |
| [ConvoDrift，ROCLING 2026](https://aclanthology.org/2026.rocling-main.2/) · [偏好数据卡](https://huggingface.co/datasets/Vihindi-K/ConvoDrift_rlhf_dataset/blob/021bbc34615d89c36075b41fe32978bfb31f336f/README.md) | 15,727 个多轮结构，六轮语气演进，五种风格角色的配对偏好。 | 单段话语的风格方向和跨会话回应偏好变化是不同目标，未核独立数据许可。 |
| [非平稳推荐基准](https://arxiv.org/abs/2612.10421) · [数据说明](https://github.com/Ton-moy/nonstationary-user-preferences/blob/25efce41011deec8c0d98ae0504c91848e85165c/README.md#L3-L57) | 合成部分有变化时点和真实设定向量，六种行为机制，报告 35,976 次互动。 | 与变点问题接近。未核独立数据许可，官方外链同时提供真实评论衍生材料。没有打开网盘或取得记录。 |

## 实际使用

选择 [DiscoverLLM](https://github.com/tsook/discoverllm/blob/205060582f8c3f22c778cf2880a1c00f518e689e/README.md#L95-L100) 的纯模拟 SVG 训练对话做选择偏差核验，补用 [TutorDuel 开发组](../../research/R18.md) 做顺序负对照。前者保留得分较高的回答，后者给出单次到访的选择概率。均缺少可辨识的长期偏好改变真值。因此检验集中在伪反应和时间误判，无法报告真实偏好改变检出率。许可、作者、修改与下载边界详见[复现说明](README.md)。
