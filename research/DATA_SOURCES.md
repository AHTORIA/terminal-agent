# 公开数据、许可与实际任务登记

2026-12-13 查验。论文数据与代码可能不是同一许可，下面按具体发布版分别登记。禁止把个人档案接入评测。工作目录在仓库外，本次只下载研究用途的官方公开文件。不得重新分发 LoCoMo、真实对话、人物提示、用户历史向量、密钥或外链图片。复现者需按下列来源的条款自行取得对应版本。[获取脚本](../experiments/fetch_public.py)固定提交和摘要。

| 发行版、归属和许可 | 内容与划分 | 本次使用及实际边界 |
|---|---|---|
| [LoCoMo，Maharana 等 ACL 2024](https://aclanthology.org/2024.acl-long.747/)，[公开长篇子集 3eb6f2c](https://github.com/snap-research/locomo/tree/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376)，[CC BY-NC 4.0](https://github.com/snap-research/locomo/blob/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/LICENSE.txt) | 10 篇机器生成且人工核验的双人对话，272 场会话，5882 轮，1986 题。不是原始论文早期 50 篇版。按会话人物整块统计 | 仅本地非商业研究。保留 9 个无法解析的证据 ID 和 4 道无来源题。检索主分母为非对抗且有证据的 1536。QA 另按五类统计。没有访问图片或外部媒体 |
| [LongMemEval，Wu 等 ICLR 2025](https://arxiv.org/abs/2410.10813)，[清理版 98d7416](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/98d7416c24c778c2fee6e6f3006e7a073259d48f)，MIT，[评测 9e0b455](https://github.com/xiaowu0162/LongMemEval/tree/9e0b455f4ef0e2ab8f2e582289761153549043fc) | S 版 500 题，23,867 个会话实例，122,416 个用户轮。6,179 个会话 ID 含 ShareGPT，故是混合公开语料，不是全合成或志愿者追踪。作者清理版与早期版有差异 | 仅本机只读检索。全部 500 题都排，报告按官方剔除 30 个拒答和 51 个无用户侧标记题后的 419 题。未把 ShareGPT 记录送给生成模型、训练或外传。不从题号或标签预测。另取得 Oracle 500 题、948 个证据会话实例，仅供读者上界，非竞争检索。M 版 2.74 GB 单列，未用于这批结果 |
| [ValidMem v1.1，MemFSM 作者，EMNLP 2026](https://aclanthology.org/2026.emnlp-main.260/)，[4bf1957，CC BY 4.0](https://github.com/zhoushuo119-creator/MemFSM/tree/4bf195721890f1a3d4e31a5631838963586cdb08/data/validmem) | 标注者编写的模板，1393 个记忆对象，466 题，170 更新、196 过期、100 混合，69 道无有效证据 | 官方已存回答复算，另做自定义单来源或拒答。后者使用显式版本元数据，改了噪声、候选和计分条件，不等于官方模型重跑 |
| [ESConv，Liu 等 ACL 2021](https://aclanthology.org/2021.acl-long.269/)，[扩展版 32c54c1](https://huggingface.co/datasets/thu-coai/esconv/tree/32c54c15e7651cd68dfab18eee39f63ff0cc1e82)，[官方研究用途说明](https://github.com/thu-coai/Emotional-Support-Conversation)，CC BY-NC 4.0 | 可能基于个人经历的众包对话。扩展版 1300 段，按官方 910 / 195 / 195。与首版的 1053 段不同 | 只用去文本的角色顺序与 8 类支持策略，预测下一轮策略。无原文入库、无生成模型。不能推出共情有效。见[协议](../experiments/esconv/PROTOCOL.md) |
| [PersonaMem-v1，Jiang 等](https://arxiv.org/abs/2504.14225)，[32k 版 a8076d5，MIT](https://huggingface.co/datasets/bowen-upenn/PersonaMem-v1/tree/a8076d5608c93ba2a28983cd78aa99b01a163ae7) | 20 个模拟人物，37 段历史，589 道四选一。严格按题设历史截止，不删重复项 | 选择题检索、无记忆和选项捷径负对照；本地 GGUF 读者与程序化评分分列。[协议](../experiments/personamem/PROTOCOL.md) |
| [PersonaMem-v2，Jiang 等](https://arxiv.org/abs/2512.06688)，[文本版 ed956de，CC BY 4.0](https://huggingface.co/datasets/bowen-upenn/PersonaMem-v2/tree/ed956dea41521fc4499acbc63f966e0fd3c053ba) | 200 个模拟人物，5000 题。按人物哈希分成 50 人探索和 150 人检验，这是本研究自定新划分 | 先做撤回、来源与问题适配。公开题和选项不可当真实体验。见[冻结清单](../experiments/personamem/PM2_SPLIT.md) |
| [第一阶段自建数据](../research_outputs/echo-continuity/reproduction_report.md)与 [第二阶段 ARC](../benchmarks/arc/README.md) | 前者 17 人 85 题；后者由不读实现的独立助手编写两个 32 人集合，186 / 180 题，520 个事件 | 旧集只回归，新的中文集检验机制与分布偏移，二者都不能代替外部竞争结论 |
| [R01 开发对话](../benchmarks/dialogue/dev.jsonl) | 20 个虚构身份、12 个场景块、73 轮，真实本地模型，模拟时钟 | 真实图和上游抽取，不是预先抽好关键词的回放。与公开基准严格分表 |
| [ES-MemEval，Chen 等，WWW 2026](https://doi.org/10.1145/3774904.3792143)，[v1.0.0](https://doi.org/10.5281/zenodo.18338564)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 18 个模拟人物、401 个会话。排除 85 个种子会话和全部支持者话语，仅在 316 个生成会话内使用求助者发言。按人自定切分 6 人开发、12 人检验 | 通用编号匹配 1,032 道，去掉人物错属的 5 道后[实际评测](R09_TEST.md) 1,027 道，其中开发组 333 道，检验组 694 道。保留不可见证据的惩罚。官方预测任务和本次检索口径见[适配说明](../experiments/esmemeval/README.md)。不将发表口径、下载包行数、适用题数混用 |
| [Echo Social v1](../benchmarks/social/README.md)，仓库自建 | 另一个出题者冻结的 12 对人物、100 次会话、128 用户轮次，模拟 45–80 天 | 配对历史与边界，题面与规则在候选实现冻结前分隔。出题者接触过早期管理接口，属于内部检验 |

## 评测适配核验

[核验代码](../experiments/reference_audit.py)从指定版本中只加载经过检查的函数，不初始化作者的外部模型。AST 摘取版本仍校验完整 Git blob ID。NumPy 2 用浮点数组转换兼容已删除的 asfarray。[回执](../results/protocol/reference.json)与[结构计数](../results/protocol/intake.json)可重新生成。

* LongMemEval 完整重跑作者的 BM25 分支、用户侧语料构建、官方掩码和会话/轮次指标。两种粒度各 500 题前 50 个名次全部一致，419 题分别核对 4 个 k × 3 项分数。未调用付费 GPT-4o，不能把检索分当官方 QA 成绩。
* LoCoMo 调用作者的 stem F1、分类和证据计分函数，与自实现对比 1986 × 5 个输入，每个比较的容差为 1e-12。它验证评分器，不是 9,930 个模型回答。第 5 类现有数据和作者脚本的字段命名不一致，用相应的对抗项作为错误选项。对照应保留固定选项顺序与类别计分。
* 非商业数据的研究结果仅报告统计和不可还原为全文的来源位置；不要将此研究许可扩展为产品语料授权，也未做任何外部部署。
