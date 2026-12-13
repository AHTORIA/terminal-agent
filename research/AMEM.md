# A-MEM 在公开长对话上的来源检索对照

**AMEM-LOC-2-v1** 研究给定同一段原文、同一编码器与同一查询后，加入 A-MEM 的分析、演化和链接扩展，能否让前十条来源更常集齐回答所需的官方证据。[冻结协议](../experiments/amem/contract.json) 于 2026-12-13 01:22 UTC 锁定，SHA-256 为 `74b023dfed238c9a2fc06e869bfa36d768ada66ef4b5225440bb9fda47e5e632`。[执行与复查步骤](../experiments/amem/README.md) 包括中断恢复和独立重计分。

## 研究对象与可比性

Xu 等人的 [NeurIPS 2025 论文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/19909c36f51abc4856b4560aff3d36d6-Abstract-Conference.html) 与 [arXiv v11，§§3–4](https://arxiv.org/pdf/2502.12110v11) 描述了笔记生成、近邻关联、已有记忆演化和检索。原文实验使用 all-MiniLM-L6-v2 等后端，表 1 报告回答 F1、BLEU-1，表 3 讨论链接和演化消融。本文止于检索，没有让模型生成最终答案，故相对论文 QA 结果的复现状态为 `not_comparable`。不得将这里的准确率直接填入论文表格，也无法计算可接受的复现误差。

选取 [agiresearch/A-mem 工程库](https://github.com/agiresearch/A-mem/tree/ceffb860f0712bbae97b184d440df62bc910ca8d) 说明中指向的 [WujiangXu/A-mem 评测仓库](https://github.com/WujiangXu/A-mem/tree/f9a173dec325d84fcc97e7828775c7b241c33466) 为主实验实现。两者均为 MIT，固定版本及每个读取文件的散列已写入协议。在本地编译审核过的原始类或方法定义，适配器从已核对字节的源码中按名称取出定义，保留函数体。模块级代码、上游日志、云 SDK、远程自定义代码、pickle 和回答提示不进入执行路径。第三方源码未随此报告重新分发。

| 论文机制 | 评测仓库的实际路径 | 本次保留或改变的行为 |
| --- | --- | --- |
| 写入与分析 | [载入对话](https://github.com/WujiangXu/A-mem/blob/f9a173dec325d84fcc97e7828775c7b241c33466/load_dataset.py#L72-L108)、[逐轮写入](https://github.com/WujiangXu/A-mem/blob/f9a173dec325d84fcc97e7828775c7b241c33466/test_advanced.py#L311-L315)、[MemoryNote](https://github.com/WujiangXu/A-mem/blob/f9a173dec325d84fcc97e7828775c7b241c33466/memory_layer.py#L305-L452) | 双方每轮各一条，含原解析器处理的图片说明、说话人格式和会话时间。保留自动抽关键词、上下文、标签，含首条记忆。 |
| 关联与演化 | [AgenticMemorySystem](https://github.com/WujiangXu/A-mem/blob/f9a173dec325d84fcc97e7828775c7b241c33466/memory_layer.py#L725-L956) | 保留 JSON schema 分支，依据写入时前五近邻决定操作。首条也调用演化，所给近邻为空。保留链接索引检查、邻居更新和计数。 |
| 索引维护 | [向量检索器](https://github.com/WujiangXu/A-mem/blob/f9a173dec325d84fcc97e7828775c7b241c33466/memory_layer.py#L605-L669)、[写入及整合](https://github.com/WujiangXu/A-mem/blob/f9a173dec325d84fcc97e7828775c7b241c33466/memory_layer.py#L725-L817) | 按原始默认 `refresh_index=False`，每 100 次正演化才整合。邻居属性变动后，索引可能暂时仍指向旧文档。整合前后序列化格式有差异，审计时都认可。 |
| 读取与查询 | [查询关键词](https://github.com/WujiangXu/A-mem/blob/f9a173dec325d84fcc97e7828775c7b241c33466/test_advanced.py#L97-L136)、[交错取链接](https://github.com/WujiangXu/A-mem/blob/f9a173dec325d84fcc97e7828775c7b241c33466/memory_layer.py#L958-L999) | 保留原提示和解析，分别使用原问题与同一份生成关键词。取十个锚点，依原顺序插入链接，保留逐项检查发生在追加之后的细节。用还原出的来源序列重建完整检索字符串，逐字匹配原函数实际返回。 |

另一个工程版本存在可观测差异。[工程主类](https://github.com/agiresearch/A-mem/blob/ceffb860f0712bbae97b184d440df62bc910ca8d/agentic_memory/memory_system.py#L159-L310) 和[查询及演化代码](https://github.com/agiresearch/A-mem/blob/ceffb860f0712bbae97b184d440df62bc910ca8d/agentic_memory/memory_system.py#L509-L718) 在受控替身检索器下连续写入八条模拟记录，触发七次演化、零次自动分析。显式调用分析则触发一次。另一个控制让展示给模型的第一邻居对应较晚写入的记录，返回位置零后，更新落在全局第一条。模拟中有效的额外链接也可能被前 k 条截断挡住。[Chroma 写入实现](https://github.com/agiresearch/A-mem/blob/ceffb860f0712bbae97b184d440df62bc910ca8d/agentic_memory/retrievers.py#L63-L83) 用内容作为向量文本。此处只定位固定代码路径的差异，不推断 Chroma 实际效果。另一个自由文本多次尝试分支未运行。

## 数据与对照

[LoCoMo 原论文](https://aclanthology.org/2024.acl-long.747/) 与[项目页](https://snap-research.github.io/locomo/) 说明了长对话的生成与人工处理流程。本地使用 [CC BY-NC 4.0 公开文件](https://github.com/snap-research/locomo/blob/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/data/locomo10.json)，与评测仓库中的同名数据有相同 Git blob `d95b872480b413d935821fdc3c84f8a8f5f29e73`。按文件顺序固定前两组，未依据分数选择。各对话单独建立记忆。只使用文件内文字，不访问外部图片、摘要或其他用户内容。

| 对话 | 会话段 | 轮次 | 全部问题 | 对抗题 | 其他无证据题 | 主评题 | 其中证据无法定位 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| conv-26 | 19 | 419 | 199 | 47 | 2 | 150 | 1 |
| conv-30 | 19 | 369 | 105 | 24 | 0 | 81 | 0 |
| 合计 | 38 | 788 | 304 | 71 | 2 | 231 | 1 |

第二段有一条重复问题文本，两个原始题位均保留。全部问题都预测。类别 1–4 且证据非空时才进入主评分。无法定位的证据仍占分母，同报剔除此题后的敏感性。类别、答案、金证据 ID 不进入检索器或生成提示。数据解析器独立检查来源位置的一一对应。

每个问题比较六种方法，每种方法各用原始查询与官方生成的共享关键词。所有方法都访问相同源记录，开销不同。向量基线直接编码与 A-MEM 写入时相同的原始字符串。

| 方法名 | 实际读取内容 |
| --- | --- |
| `amem` | 演化后索引的十个锚点与关联记忆按评测代码交错展开，按首次出现去重，取最前十个唯一来源。 |
| `anchors` | 相同演化后索引的十个锚点，省略读取时的关联扩展。 |
| `analysis` | 演化前被动捕获的首次分析文档，复用同一批分析结果。 |
| `dense` | 原文向量余弦相似度，排序含并列处理与上游检索器保持一致。 |
| `bm25` | 原文词项，项目共用实现，k1 为 1.2，b 为 0.75。 |
| `rrf` | 原文向量与 BM25 的倒数排名融合，偏移量 60。 |

主比较为 `amem.keywords − dense.keywords` 的配对全部证据覆盖率差。对每题以全部金证据都在前十个不同来源内记 1 分。另列逐对话、逐类、胜平负、前 1/5/10 的证据召回、任一命中、全部命中、MRR 和 nDCG。保留不截断链接的完整轨迹，并与逐题同样多的唯一来源向量检索分开对比。等条数无法保证等上下文长度。两组对话不足以支持总体显著性推断，问题数也不能视为独立受试者数。

## 本机条件与验收

生成器改成本地 Qwen2.5-1.5B-Instruct Q4_K_M GGUF，llama.cpp 使用单槽、上下文 12,288、温度 0、种子 1729、每请求上限 1,000 token。向量后端改为 BGE-small-en-v1.5 的本地量化 ONNX，CPU 两线程，单条编码，最多 512 token，384 维归一化 CLS。只有外部问题加检索查询前缀，写入时的近邻搜索仍按记忆文本编码。相同字符串缓存复用，问题和记忆使用不同缓存键。后端、采样、量化、固定截断和任务口径均可能影响数值。没有下载新模型，未计费。

[原始定义适配器](../experiments/amem/official_adapter.py) 与[本地调用账本](../experiments/amem/requests_local.py) 只在临时工作目录运行。Python 进程清理继承的用户配置、关闭遥测，只允许回环连接和已核验的本地服务器，不等同于操作系统级出站防火墙。每次启动 7,200 秒后停止发新请求，已落盘调用按输入、输出及版本摘要续接。HTTP 失败或校验失败时停止并留档，不改用云端，不人工修复模型返回。解析退化、长度截断、空字段、链接计数、邻居变更与索引滞后均独立记录。计划 788 次分析、788 次演化、304 次关键词生成，共 1,880 次。未通过完整性检查时不得从局部得分得出结论。

[CPU 验收记录](../results/amem/preflight.json) 包含冻结数据形状及散列校验、受控小样本与全量同规模中断恢复。合成控制只验证程序行为，推理请求由模拟响应代替，向量计算使用本地 ONNX。小样本验证了 101 条写入、一次整合、一次非法链接拒绝，以及缓存缺失、请求漂移、HTTP 503 和超时均会终止。全规模控制在第 207 个请求完成后中断，恢复复用这 207 个响应，补齐 1,673 次模拟请求，再重放全部 1,880 次并逐项核对排名、统计及计量文件。

## 正式测量

首次 `q25` 运行在 2026-12-13 01:42:48 UTC 启动，9.406 秒后退出，[启动失败记录](../results/amem/startup_failure.json) 中三类模型请求均为 0，尚未开始写入。Windows 下 `subprocess.Popen` 未显式传入 `executable` 时，进程审计回调得到空值，检查可执行文件路径时异常。随后临时文件清理遇到占用，外层记录只保留了 `PermissionError`。启动器的修订范围限于显式传入已核验的可执行文件路径，保留原有进程限制。复跑应使用独立目录与新签名，不能沿用失败目录的签名。

独立目录 `q25b` 的签名为 `586edc31bf2e2eb818d4be1a33362d6078f77206dbc06b9393838c1e0c69cc3a`。与首轮签名 `9867d0a822aa533c85f92a93312e4095c5384409604c24f1d179ed968a75f35d` 相比，只有 `local_endpoint.py` 的内容散列变化。首条请求已进入服务端并成功落盘。待正式模型运行和离线重放完成后登记结果。以上程序验收不提供真实模型性能估计。
