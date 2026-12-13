# R14P 独立人物登记　2026-12-14 北京时间 02:52

登记时没有下载、解压、生成或评分 user_b、user_c、user_d 的回放。冻结时读取了公开校验表、成员规则、本地权重和程序。开发只用 user_a。[代码快照](../experiments/procedure_suite/suite.py) 对应本地 edef8f9。以[实际注册 JSON](../experiments/procedure_suite/registered.json) 中各文件 SHA、环境和构造参数为准，注册文件原字节 SHA-256 为 301a60eaed5b28ca376ead892ec6645bfa2202c82a3c2bd6ec0b451c0736a655。第一次发布到独立研究分支并验证后才允许获取三个归档。

## 范围与盲法

固定 [MemPABench 版本及字段](../experiments/procedure_public/sources.json)、既有 deepseek_deepseek-v4-flash/nanobot_file_memory 交互前缀及其原行动。数据是公开模拟轨迹。Simulated agent 历史并非由本次模型生成。每个方法复用相同会话投影、动作可见性、探针、时间截点和模型，在本机生成抽取、更新及菜单读取，模拟用户不会改写历史。固定历史不存在学习后下一轮用户会怎样回复的反事实信息。无法据此测量帮助了多少真实用户，也不等同官方交互榜分数。

- 使用导入守卫逐人校验 SHA，只准读取指定成员投影，见[访问审计](R14_DATA_GUARD.md)。先验证整组预测、第一次真实 HTTP 内容、来源、截点、缓存、成本、重复与缺失文件。全部 12 个作业完成后才能统一读标签。禁止单人抢先评分、删减失败组、按命中重跑或改变选择。
- 按注册中的人物顺序、模型、预算执行。可为提高可恢复性按原顺序分组启动，复用已验证的抽取和完全相同的读者请求。未完成的中断要保留日志、原请求摘要和字节。未证实请求是否发生的空缺不得记免费。中断恢复如果不能保留账本，整个方案标为未完整完成。发布前保留单一工作目录、全部文件摘要及验证回执。打分开始即写入按验证摘要命名的独占标记，成功后写总报告摘要。拷贝整个目录仍可绕过本地约束，因此另登记首次回执。
- Qwen3-4B-Instruct-2507 量化模型是预选主模型，Qwen2.5-1.5B-Instruct 为预定跨模型检验。温度 0，种子 1729，12,288 上下文，指令最多 6,144 字符，编辑输出 1,536 token，菜单读者 160 token。V3 定义观察者未通过开发替换条件，保留 anchored，读者固定 menu。正反两序都做，不按得分选顺序。跨模型、顺序、问题均不算额外人物。多种子不确定性另见合成交互实验。

## 竞争组与预算

每个模型及人物有 35 个 cap 条件及 12 个 native 条件，共 282 个条件实例，详见注册文件。主比较用 cap。每臂每段历史最多一次上游抽取，或累计最多会话数次编辑，另有相同数量的读者槽。这里的 cap 组不同时使用两种上游调用。无观察和无编辑的条件不强迫空耗。等上限不意味着实现消耗相同，全部报告逻辑与物理 HTTP、输入输出 token、失败、截断、延迟和缓存分摊。

| 问题 | 实验条件 |
|---|---|
| 无程序变化、事实和动态示例 | none，facts，fewshot |
| 每段和固定批次直接编辑 | plain1，plain7 |
| 官方 LangMem 0.0.30 | prompt_memory1、prompt_memory7、gradient7、默认 metaprompt7 以及官方配置的最多一轮和两轮反思。后两项单列，不覆盖五步默认。 |
| 不依赖 LLM 语义判断的强对照 | log_last、log_majority、log_bm25、log_ctw、log_pa、log_pa_lag |
| 同观察的竞争组 | last、last_global、vote、batch、point、delete、integral、derivative、cusum、ix_request、ix_memrl_value、ix_ievo_matrix。区分论文代码、适配和本地规则，见 [B5](B5.md)、[独立方法](R14_COMPETITOR.md)。 |
| 同观察的候选与消融 | k_advice 主方法、k_scope0 去掉一次例外、k_commit 只认一致方向、k_carry 沿用上一次确定方向。k_advice_fast、k_scope0_fast 改变漂移速率且成对比较。 |

native 组用原生编辑次数，包括官方 prompt_memory7、gradient7、metaprompt7 和 metaprompt_two7，以及相同读数投影的 signal_plain7、signal_prompt_memory7、signal_gradient7、signal_metaprompt7、pid_prompt。另重复 none、last、k_advice 量化解码变化。signal 方法同时用到上游识别与编辑器，不能与 cap 抽取方案称为等预算。官方代码版本和源码核验见[审查](R14_OPTIMIZER_AUDIT.md)。所有有效空更新照实保留，异常和超长沿用上次策略，读取失败记错。

## 事前预测与评分

主指标为每个人 28 个末测中，同题正反两序均选中正确设置的比例，之后三人等权。对每种菜单顺序另报原分母下的 PSA、5 个前测、5 个变更单元两端都对的 PET、真实不同情境两端都对的 CS、E3 与 E4。若某人 CS 分母为零，报告不可定义、人数与有效分母，不用零代替。正反序逐格有差异就报告敏感率，两个同样的无效输出都不算正确。按人、方法、顺序报告 5 项改变后命中和其余 23 项命中。只把 PET 用作同格前后适应的证据，不把其余 23 项成功称为没有遗忘。

| 编号 | 固定证伪标准 |
|---|---|
| P1 | q4 cap 中 k_advice 的主指标必须严格高于 last、log_last、fewshot 三者各自的结果，且相对 last 不得有任何一人退步。 |
| P2 | q4 cap 中 k_advice 主指标必须严格高于该组五个官方配置和每段 Prompt Memory 的最高三人等权值，以最强配置比较。另比较只在编辑正常返回的合理原生配置，不能用默认方法故障代替整体领先。 |
| P3 | q4 cap 中同漂移速率的 k_advice 必须比 k_scope0 主指标更高，且双序同时正确的 PET 不下降。快速成对版本只作敏感性检验。 |
| P4 | 在两种模型的 cap 组，k_advice 双序均对的 PET 均严格高于 k_commit，且主指标不下降。 |
| P5 | 在 smp cap 上重复 P1 和 P2 的全部不等式，才算预期的跨模型方向得到支持。 |
| P6 | q4 native 使用相同上游观察后，signal_gradient7 的主指标高于 gradient7 且 signal_prompt_memory7 高于 prompt_memory7，才支持这种信息压缩在两个优化器上一致有益。开销另计。 |

事前阈值是方向性证伪条件。任何未满足的合取条件均报告失败或证据不足。三位人物无法支持一般人群显著性。逐人报告差值、胜平负、去掉任意一人后的均值区间，附所有 8 个符号重排的双侧尾比例作为描述性对照。即使三人同向无平局也最低为 0.25，不能把 84 题、两种菜单或几百个条件当成独立样本。补充逐人整簇有放回的 27 种均值分位及逐人原始数据，标为小样本敏感性，不能赋予可靠总体覆盖保证。不用最终人物重新调参。若改进，另行冻结新数据。

## 复验入口

执行已登记环境下的 [suite 协调器](R14_SUITE.md)，从 [fetch 脚本](../experiments/procedure_release/fetch.py) 取数据，生成命令时需与注册中两个本地模型、服务器的 SHA 一致。冻结点以 LF 文本复原，完整归档、选项原文、凭证和本地端点日志留在仓库之外。研究用途的提示回放不接入真实个人档案。
