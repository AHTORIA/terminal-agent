# R14　从 LangMem 读到 Echo 的策略更新

2026-12-13。已查阅 [Memory for agents](https://www.langchain.com/blog/memory-for-agents)、[LangMem 仓库](https://github.com/langchain-ai/langmem/tree/103dbd0c9e11eefd652e792bd4597aece8de2456)、[概念文档](https://github.com/langchain-ai/langmem/blob/103dbd0c9e11eefd652e792bd4597aece8de2456/docs/docs/concepts/conceptual_guide.md)、[发布介绍](https://www.langchain.com/blog/langmem-sdk-launch)、[LangChain 记忆说明](https://docs.langchain.com/oss/python/concepts/memory)及下列实际文件。基线固定在 2026-12-10 的 [103dbd0](https://github.com/langchain-ai/langmem/commit/103dbd0c9e11eefd652e792bd4597aece8de2456)，源码包标称 0.0.30，按 [MIT](https://github.com/langchain-ai/langmem/blob/103dbd0c9e11eefd652e792bd4597aece8de2456/LICENSE) 使用。官方库单独安装，未改源文件或默认优化提示。两个相同包号的安装不一定对应同一提交，执行前将所有 Python 源文件按相对路径、LF 规范化后逐个校验。测试、命令、核对脚本见 [procedure](../experiments/procedure/README.md)。

## 原设计和适用边界

以一次陪伴为例。用户说自己周一要面试，这是可以撤回的事实。上次先听完、再一起梳理问题，用户说松了一口气，这是有来源的一段经历。以后面对同类倾诉怎么开始，是要在新情境执行的规则。事实和反应可以是规则的证据，但一次有利的回应可能来自面试结果、话题转移或对方的礼貌。不能据此认定规则有效。

| 原生机制 | 实际调用及假设 | Echo 的取舍 |
|---|---|---|
| 语义集合和档案 | [抽取与修订](https://github.com/langchain-ai/langmem/blob/103dbd0c9e11eefd652e792bd4597aece8de2456/src/langmem/knowledge/extraction.py#L341-L445) 将已有记录和新消息交给 Trustcall。模型返回新增、更新或允许的删除，按文档 ID 取该步最新结果，多步可停止。[用户档案例子](https://github.com/langchain-ai/langmem/blob/103dbd0c9e11eefd652e792bd4597aece8de2456/docs/docs/guides/manage_user_profile.md)说明单文档方案。 | 复用结构化格式与合并思想。只保留新档案会失去“最初怎样”的证据。需要旧陈述、有效时间、撤回权限与来源角色独立。 |
| 巩固 | [存储管理器](https://github.com/langchain-ai/langmem/blob/103dbd0c9e11eefd652e792bd4597aece8de2456/src/langmem/knowledge/extraction.py#L1139-L1280) 按命名空间查既有记录，生成稳定内部键，整合新建与既有内容。后续 phase 可只看整理后的材料。最后提交变化项和删除项。 | 检索漏掉旧记录就不易发现冲突，只看上一轮提炼物还可能复制错误。可用作重建候选，不能作为用户忘记一事的权限依据。 |
| 情节与动态示例 | [Episode 例子](https://github.com/langchain-ai/langmem/blob/103dbd0c9e11eefd652e792bd4597aece8de2456/docs/docs/guides/extract_episodic_memories.md) 记录前情、行动及后果等，遇到新任务先查相似情节，再动态构造示例。 | 保留原行动与用户后续的可见反馈，不记录隐藏模型推理。设置最近同类行动、BM25 与少样例读者，辨别重复先前行为和真正纠错。只存成功例会造成幸存偏差。 |
| 同轮写入 | [同步示例](https://github.com/langchain-ai/langmem/blob/103dbd0c9e11eefd652e792bd4597aece8de2456/docs/docs/hot_path_quickstart.md) 与 [工具实现](https://github.com/langchain-ai/langmem/blob/103dbd0c9e11eefd652e792bd4597aece8de2456/src/langmem/knowledge/tools.py) 在执行时管理和查询记忆。 | 尊重这一轮的明确要求不能等到次日。拒绝、手动纠正及删除立即生效，越过模型推断。对含糊反应可以推迟长期策略变更。 |
| 后台更新 | [调用示例](https://github.com/langchain-ai/langmem/blob/103dbd0c9e11eefd652e792bd4597aece8de2456/docs/docs/guides/delayed_processing.md) 与 [LocalReflectionExecutor](https://github.com/langchain-ai/langmem/blob/103dbd0c9e11eefd652e792bd4597aece8de2456/src/langmem/reflection.py#L254-L471) 使用线程 ID、等待队列、取消标记及 future。连续提交可取消未处理任务。 | 延后只改变调度。它不能确定反馈归因、自动去重已经执行的任务或保证跨崩溃恢复。真实应用需有档案版本、重放界限和删除屏障。 |
| 程序性规则 | [优化示例](https://github.com/langchain-ai/langmem/blob/103dbd0c9e11eefd652e792bd4597aece8de2456/docs/docs/guides/optimize_memory_prompt.md)、[选路](https://github.com/langchain-ai/langmem/blob/103dbd0c9e11eefd652e792bd4597aece8de2456/src/langmem/prompts/optimization.py#L251-L286) 和 [多模块](https://github.com/langchain-ai/langmem/blob/103dbd0c9e11eefd652e792bd4597aece8de2456/src/langmem/prompts/optimization.py#L375-L456) 将一个或多个轨迹与反馈交给优化器重写行为指令。 | 作为正式 B4 直接运行。限制可改部分为未明确指定的支持方式，保持本轮意愿、隐私、事实核验与现实联系的优先级。生产图不直接执行模型写出的任意指令。 |

## 三个同名入口背后的差异

1. [prompt_memory](https://github.com/langchain-ai/langmem/blob/103dbd0c9e11eefd652e792bd4597aece8de2456/src/langmem/prompts/stateless.py#L146-L243) 走 PromptMemoryMultiple。直接把会话和可选反馈序列化，每批一次结构化更新。[提示词](https://github.com/langchain-ai/langmem/blob/103dbd0c9e11eefd652e792bd4597aece8de2456/src/langmem/prompts/prompt.py) 允许模型返回不更新并清空新文本。同步和异步多轨迹实现都取新文本做变量处理，未先读取更新位。与 [另一条有状态图](https://github.com/langchain-ai/langmem/blob/103dbd0c9e11eefd652e792bd4597aece8de2456/src/langmem/prompts/stateful.py#L16-L47) 的写入条件不同。空更新行为已用模拟传输验证，实际模型产生空值的频率需另测。
2. [metaprompt](https://github.com/langchain-ai/langmem/blob/103dbd0c9e11eefd652e792bd4597aece8de2456/src/langmem/prompts/metaprompt.py#L206-L260) 在中间步骤允许提出结果，但同步实现只在最后一步返回强制工具调用的结果。默认最小 1、最大 5。空文本或以 no recommend 开头会回到旧文本。Trustcall 可能为修复参数另发请求。以 HTTP 计数为准。
3. [gradient](https://github.com/langchain-ai/langmem/blob/103dbd0c9e11eefd652e792bd4597aece8de2456/src/langmem/prompts/gradient.py#L207-L291) 先收集文字诊断。默认至少一轮反思，再允许建议，最后一步强制给出建议。无需调整时早停，否则[再生成完整新指令](https://github.com/langchain-ai/langmem/blob/103dbd0c9e11eefd652e792bd4597aece8de2456/src/langmem/prompts/gradient.py#L362-L399)。这里没有对基础模型权重求导。单次有轨迹且无重试的默认路径需要 2 至 6 次模型调用。无轨迹则返回原提示。
4. [多模块优化](https://github.com/langchain-ai/langmem/blob/103dbd0c9e11eefd652e792bd4597aece8de2456/src/langmem/prompts/optimization.py#L395-L456) 先挑待改模块，此版本同步分类提示仅拼接名称与内容。传存在 `when_to_update` 的单模块会走分类流程，但分类器没有读到该字段的约束内容。在接口测试中加入哨兵复核过。不能用此字段强制实现授权。变量检查见 [提取和修复](https://github.com/langchain-ai/langmem/blob/103dbd0c9e11eefd652e792bd4597aece8de2456/src/langmem/utils.py#L164-L247)。官方格式器为会话标签生成随机 UUID。即便固定解码种子，提示也可能逐次变化。正式比较同时保留原生列表接口和同一规范字符串接口，后者属于适配。

## 复现和反驳

* 读取上游 [搜索序列化测试](https://github.com/langchain-ai/langmem/blob/103dbd0c9e11eefd652e792bd4597aece8de2456/tests/test_search_memory_tool.py)、[同步摘要测试](https://github.com/langchain-ai/langmem/blob/103dbd0c9e11eefd652e792bd4597aece8de2456/tests/short_term/test_summarization.py)、[异步摘要测试](https://github.com/langchain-ai/langmem/blob/103dbd0c9e11eefd652e792bd4597aece8de2456/tests/short_term/test_summarization_async.py) 和 [文档测试入口](https://github.com/langchain-ai/langmem/blob/103dbd0c9e11eefd652e792bd4597aece8de2456/tests/test_docstring_examples.py)。文档示例可能初始化远程模型，未运行包含在线模型的全套测试。选择的搜索与摘要离线组共 32 项。
* 初次用项目的 LangChain Core 1.9.4，30 项过。两条缺 ID 测试失败，因为单独构造的 AIMessage 已自动得到 ID。切换至上游锁定的 1.6.1 等依赖后，直接构造的 ID 为 None，32 项通过。两环境的官方 LangMem 源码树相同。一条 Trustcall 弃用预警仍在。
* 另用 8 个[脚本响应测试](../experiments/procedure/test_langmem_contract.py) 对公开 factory 做真实序列化与解析。再对用户提供的 [1fd63cc](https://github.com/AHTORIA/terminal-agent/commit/1fd63cc2e9dbbe2c0bd8addebd240e23b2fdf583) 做逐文件哈希核对。四文件原样保留。[五组接口测试](../experiments/echo_langmem/test_pilot.py) 在锁定环境复跑，1 条测试含 5 个子用例、15 个聊天图探针，响应由脚本给出。两类结果都不能证明用户受益。
* 该试验的 `Writer` 只替换默认语气，没有正式的跨月更新状态。探针每次重新建库，因此固定策略对照不测旧档案作用。上游历史是固定合成前缀。保留这一入口先验证真实模型是否会调用工具。进一步分开同轨迹策略实验与从新用户发言到最终交付的整图实验。

## 后续演化与待验证假说

[LangChain 对 Agent Builder 记忆的说明](https://www.langchain.com/blog/how-we-built-agent-builders-memory-system)和 [LangSmith Engine 对可观测目标的说明](https://www.langchain.com/blog/goal-oriented-agent-improvement-langsmith-engine)给出产品设计参照。实际目标的可观测性会限制闭环优化。产品文章没有为长期陪伴的隐式反馈提供因果标签。这些服务不进入本实验，所有实验只走本地进程。

跨用户检验应把“听见了反馈”“正确分配给某次行动”“更新多少”“面对新的情境能否执行”分开。一个保持不变的策略可取得零有害更新率，却永远跟不上反转。每次都改可能在真偏好突然改变时获胜。故同时测稳定、突变和矛盾情境，给两种解释均留下被证伪的机会。
