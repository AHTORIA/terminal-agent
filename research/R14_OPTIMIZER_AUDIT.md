# R14P　为什么原版 MetaPrompt 没有写入任何更新

2026-12-13，独立只读核查。只复算 MemPABench 公开合成开发人物 `user_a` 在源代码快照 `3e51173` 上的 V1 归档。范围限于编辑器和读出摘要的一致性。未取评分标签、留出人物或后续模型运行，未启动服务、调用模型或模拟模型响应。原试运行、原生机制和读出问题分别见[试跑](R14_PILOT_REAL.md)、[LangMem](LANGMEM.md)、[阶段记录](R14_STAGE_1.md)。脚本及复算方法见[核查目录](../experiments/optimizer_audit/README.md)。

**证据支持的结论**　官方同步实现即使在中间拿到输出工具，也继续反思到指定的最后一步。V1 的 `metaprompt7` 所有窗口都有至少一次截断。8 个窗口走到强制最终步，在该步截断后记录 `IndexError`。另 7 个窗口在截断后的下一次请求收到 HTTP 400。两条故障路径都未产生可用更新。中间步骤的工具名无法证明有有效参数，更不能代替官方最终结果。现有证据不能把根因唯一归到模型、服务器或 SDK。

## 一　真实本机运行的归档证据

原始计量口径见[汇总](../results/r14p/r14p-user_a-q4-all.json)。99 个交互前缀由冻结实现重新投影，核验输入、提取、编辑截止、每窗原策略、请求预算、失败回退、新策略和两种菜单顺序的读出摘要。只读 `user_a` 的特征加载器，未调用评分器。以下为[独立重计](../experiments/optimizer_audit/receipts.json)。次数均为编辑阶段的逻辑 HTTP 请求，含失败，请勿与共享调用后的设备总量相加。

| 编辑方式 | 窗口 | 实际改变 | HTTP 200 / 400 / 500 | 触顶停止 | 窗口错误 |
|---|---:|---:|---:|---:|---|
| `metaprompt7` | 15 | 0 | 61 / 7 / 0 | 25 | 8 个 IndexError，7 个请求被拒 |
| `signal_metaprompt7` | 4 | 0 | 20 / 0 / 0 | 8 | 4 个 IndexError |
| `gradient7` | 15 | 6 | 41 / 1 / 3 | 10 | 5 个 IndexError，4 个 HTTP 异常 |
| `signal_gradient7` | 4 | 2 | 12 / 2 / 0 | 4 | 2 个 HTTP 异常 |
| `prompt_memory7` | 15 | 4 | 15 / 0 / 0 | 10 | 10 个 LengthFinishReasonError |
| `plain7` | 15 | 12 | 15 / 0 / 0 | 0 | 0 |

信号版仅对通过既有验证的子集更新。上述方法的可见内容、输出结构、调用链各有差别，只用于找故障位置。15 窗与 4 窗来自同一人物，不能当作独立用户。两个 MetaPrompt 组各自的原序与反序读出摘要均逐一等于 `none`，它们的答题分数不能用于估计成功学习的收益。

### 原版 15 个窗口的分叉

| 窗内第几个请求 | 尝试 | HTTP 400 | 正常工具停止 | 长度停止 | 返回名含目标工具 | 截断仍有任一工具名 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 15 | 0 | 15 | 0 | 0 | 0 |
| 2 | 15 | 0 | 13 | 2 | 0 | 0 |
| 3 | 15 | 0 | 8 | 7 | 13 | 5 |
| 4 | 15 | 7 | 0 | 8 | 0 | 0 |
| 5 | 8 | 0 | 0 | 8 | 1 | 1 |

* 8 个窗口的前三次均以 `tool_calls` 结束，第三次返回名含 `OptimizedPromptOutput`，随后第 4、5 次都触及 512 个输出 token。第 5 次只允许目标工具，7 次无返回工具名，1 次有名。窗口最终均报 `IndexError`。信号版 4 个窗口都重复了第三步出现输出工具、随后两次截断的过程。
* 另 7 个窗口在第 4 次收到 HTTP 400。其中 2 个此前连续两次截断且无工具名，5 个前一次截断且有一个工具名。V1 将该异常归为 `OpenAIInvalidRequestError`。调用经过本机兼容端点，异常类名不能用来判断外部服务状态。
* `gradient7` 有 11 个窗口走到指定输出工具的最后请求。6 个以 `tool_calls` 停止并成功，5 个均已出现工具名、却在触顶后以 `IndexError` 失败。另 4 个窗口在此前收到 HTTP 异常。即使有工具名，最终动作仍须经完整的类型验证和优化器返回。一个未报错窗口也可能只返回旧策略。
* `metaprompt7` 合计 68 次尝试，剩 31 次编辑预算。61 次有用量，已计输入 252,394、输出 21,970 token，请求时间相加 408.562 秒。7 次无用量，不能当成实耗为零。最大已计输入 5,350、输入加输出 5,862，配置上下文 12,288。400 前一个成功 HTTP 请求的输入为 2,419 至 4,721。失败请求本身的输入长度未知，归档足以排除编辑调用次数用尽，无法排除个别失败请求的上下文问题。

## 二　哪些机制可以在无模型条件下确认

项目基于本机 Qwen3-4B-Instruct-2507 量化权重，温度 0，种子 1729。此次只核对既有运行标识和库代码。V1 的 LangMem 0.0.30 固定在 [103dbd0](https://github.com/langchain-ai/langmem/tree/103dbd0c9e11eefd652e792bd4597aece8de2456)，配套 [Trustcall 0.0.39](https://pypi.org/project/trustcall/0.0.39/)、LangChain OpenAI 1.6.0、LangChain Core 1.6.1、Pydantic 2.13.5。下列客户端源码按安装文件指纹核对，Trustcall 的链接指向相同文件内容的提交。完整 SHA 与结构结果见[契约复算](../experiments/optimizer_audit/contract.json)。

1. **调用顺序。** V1 未传反思配置。[固定版本常量](https://github.com/langchain-ai/langmem/blob/103dbd0c9e11eefd652e792bd4597aece8de2456/src/langmem/prompts/metaprompt.py#L15-L24)为最大 5、最小 1，[同步循环](https://github.com/langchain-ai/langmem/blob/103dbd0c9e11eefd652e792bd4597aece8de2456/src/langmem/prompts/metaprompt.py#L223-L260)前四步开放思考、批评、输出三种工具，客户端把 `any` [绑定为 required](https://github.com/langchain-ai/langchain/blob/3478c28ef21435162cb67abbd2aaef67c7cd8981/libs/partners/openai/langchain_openai/chat_models/base.py#L2455-L2471)。只有最后一步指定输出工具，直接取 `response["responses"][0]`。中间步骤把助手消息加入历史，只给 `ai_msg.tool_calls` 中的条目加空工具回执。若[线上文档](https://langchain-ai.github.io/langmem/reference/prompt_optimization/)的默认步数与安装包不一致，复算以源码、绑定与实际请求三者为准。`metaprompt7` 的 7 指交互分组粒度。
2. **参数可解析性。** LangChain [入站转换](https://github.com/langchain-ai/langchain/blob/3478c28ef21435162cb67abbd2aaef67c7cd8981/libs/partners/openai/langchain_openai/chat_models/base.py#L232-L255)将解析失败的调用送入 `invalid_tool_calls`。[出站转换](https://github.com/langchain-ai/langchain/blob/3478c28ef21435162cb67abbd2aaef67c7cd8981/libs/partners/openai/langchain_openai/chat_models/base.py#L418-L433)仍序列化有效与无效两类。Trustcall [只遍历可解析的工具调用](https://github.com/hinthornw/trustcall/blob/8c7312b591542cf9349ce00d2811e890ea6eef91/trustcall/_base.py#L1540-L1583)，[仅对错误工具回执安排修补](https://github.com/hinthornw/trustcall/blob/8c7312b591542cf9349ce00d2811e890ea6eef91/trustcall/_base.py#L353-L403)。完全没有可解析调用时，该分支得不到错误回执，单纯增加修补次数解决不了这种输入。
3. **空结果可以精确触发下标异常。** [独立最小测试](../experiments/optimizer_audit/minimal.py)只对空消息和参数仅含单个左花括号的类型边界执行实际转换与 [Trustcall 的纯状态过滤](https://github.com/hinthornw/trustcall/blob/8c7312b591542cf9349ce00d2811e890ea6eef91/trustcall/_base.py#L423-L476)。两例均得到 1 条消息、0 个已验证结果，按源码取首项均抛 `IndexError`。第二例还保留 1 个无效调用，出站再次出现 1 个调用。这里没有提交请求、注入模型返回值或重写官方流程。V1 缺少堆栈和实际参数，只能确认该路径可达，不能逐例认定是同一行报错。
4. **另一处独立边界。** [输出模式](https://github.com/langchain-ai/langmem/blob/103dbd0c9e11eefd652e792bd4597aece8de2456/src/langmem/utils.py#L209-L245)要求字段 `improved_prompt` 出现且类型允许空值。传入 `None` 时该版本的前置字符串处理实际抛 `TypeError`。V1 窗口未记录这个错误，不能把它计作本次故障。任何兼容层若将空值直接填成旧策略，都会改变官方行为。

## 三　HTTP 400 的条件性解释

原运行记录的服务程序 SHA-256 为 `7398415776427543d9c123a8473f20890f310d72cf6cc7500cf54266c6558ff6`。本次只读同一文件，哈希一致。主实验者另行提供的版本输出为 `1.1.1-dev`、build 12977、提交简写 `1579b0254`，对应 [llama.cpp 1579b0254527](https://github.com/ggml-org/llama.cpp/commit/1579b02545274244eb159d204218d8dfab37baf0)。通过官方仓库逐文件查阅，未在本地重新构建或验证二进制与源码逐指令相同。

* [默认开启助手预填](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/common/common.h#L689)。V1 启动命令没有显式关闭。[命令行或环境变量](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/common/arg.cpp#L3868-L3877)可覆盖默认值，原环境未留痕。
* [请求解析分支](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/tools/server/server-common.cpp#L1592-L1620)在自动预填开启且尾消息是助手时，若前一条也是助手会抛 `invalid_argument`。尝试续写带工具调用的助手消息也会抛出同类异常。[服务异常映射](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/tools/server/server.cpp#L68-L82)将它映射到 400。连续两次无名截断可能留下两个助手尾消息。另 5 例若带名调用参数损坏、末尾未配上工具回执，则可能触发后一分支。两者均依赖未记录的实际消息结构和启动状态。
* `gradient7` 的 3 次 HTTP 500 前一步都在带两个工具名时截断。服务器[仅在模板要求对象参数时](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/common/chat.cpp#L1669-L1671)尝试[将历史调用参数解析成对象](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/common/chat.cpp#L1320-L1335)，此处的运行时异常可落入 500。未验证原模板条件和失败参数，此解释仅供排查。

这 7 条 MetaPrompt 失败请求都没有错误分类提示。服务器日志当时位于临时目录，归档只有状态和摘要。不能还原模型正文、逐次证明服务器拒绝理由，也不能将 400 统一计作上下文超限。反过来，禁用预填即使消除了某类 400，也可能只把错误推迟到参数解析或强制输出阶段。

## 四　可证伪的官方参数修复试验

[官方工厂](https://github.com/langchain-ai/langmem/blob/103dbd0c9e11eefd652e792bd4597aece8de2456/src/langmem/prompts/optimization.py#L260-L269)接受 `config`。优先在独立新组使用以下构造，保留官方提取器、模板和最后一步的返回约定。此处的 `model` 应由原隔离流程提供。

```python
from langmem import create_prompt_optimizer

optimizer = create_prompt_optimizer(
    model, kind="metaprompt",
    config={"min_reflection_steps": 1, "max_reflection_steps": 2},
)
```

[结构测试](../experiments/optimizer_audit/contract.py)在原始每窗起点，使用已安装工厂与实际工具绑定，按 V1 的规范 JSON 计算首个请求的 SHA-256。两个 MetaPrompt 组一共 19 个窗口。六种设定的首个 `messages` 指纹均有 19 个吻合。下表为完整首请求体吻合数。A 允许三种工具，R 只允许思考和批评，F 指定输出工具。修补调用另计。

| 组名 | 最小 / 最大 | 名义步骤 | 首请求体吻合 | 隔离的变化 |
|---|---|---|---:|---|
| `default_512` | 1 / 5 | AAAAF | 19 / 19 | V1 基线 |
| `short_512` | 1 / 2 | AF | 19 / 19 | 只保留第一步，再强制输出 |
| `three_512` | 1 / 3 | AAF | 19 / 19 | 把第三步改为强制输出 |
| `direct_512` | 1 / 1 | F | 0 / 19 | 无反思历史，直接指定工具 |
| `reflect_512` | 3 / 3 | RRF | 0 / 19 | 中间禁用输出工具 |
| `default_1024` | 1 / 5 | AAAAF | 0 / 19 | 只提高每次输出上限 |

这些是**单窗起点固定的结构验证**。归档不含中间内容，不能重建第二步以后的请求。若新组真的写入更新，之后窗口的原策略就会变化，表中匹配率也不再适用于自由运行的新轨迹。没有从第三步猜测最终文本，也没有产生任何新的模型成效数据。

1. 先把 `short_512` 与基线按相同输入、截止、模型、读出、总调用上限和策略容量独立运行。若强制输出仍普遍截断，缩短历史就不足以解决问题。再用 `direct_512` 隔离跨步历史，并用 `three_512` 检查第二次反思的代价。即使只保留一步，模式依然要求分析与完整更新文本。
2. 固定默认反思次数，另测 `default_1024`。保持同样的 2,400 字符接纳限制，单列超容量与输入、输出 token、失败和耗时。更高输出上限提高了可能成本，不能宣称计算预算相等。若截断减少但有效更新未改善，单靠放宽生成上限无法解决问题。
3. 服务端另开一组，只改 `--no-prefill-assistant`，记录实际开关及启动参数指纹。请求体的 `continue_final_message=false` [会解析为 NONE](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/common/chat.cpp#L749-L765)，上述自动预填分支仍可能生效。若错误从 400 转成 500 或空结果，继续计作失败。
4. V1 回放代码没有反思配置参数，编辑缓存键只有组名、类型、旧策略与可见数据。正式试验需新组名、新输出目录，冻结反思配置、服务开关和源码指纹，避免复用旧缓存。每窗保留失败回退，分别报 HTTP 尝试、触顶比例、目标工具有效输出、实际更新、读出有效率与两序全题成绩。只新增脱敏事件计数，包括末尾角色组合、有效及无效调用数、模式校验失败、结果条数、发生阶段、预定义错误类别。不要记录对话、工具参数或原始异常文本。

**判定边界**　目前能够确认的是默认契约可产生空结果、实际失败集中在截断之后、官方参数能够改变强制输出的时点。尚无证据证明哪个修复能提高支持质量。若默认实现不能运行完成，应继续如实保留失败，并把更改配置的结果单列。
