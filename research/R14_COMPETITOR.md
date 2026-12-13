# R14P 独立竞争对照　从已发生动作的反馈更新默认设置

2026-12-13。[适配器](../experiments/implicit_control/policy.py) · [官方组件和许可](../experiments/implicit_control/upstream/README.md) · [原实现数值核对](../experiments/implicit_control/parity.py) · [手制测试](../experiments/implicit_control/test_policy.py)。

**本轮结论。** 在 [R14P 的同一可见历史接口](../experiments/procedure_replay/interface.py) 上可以直接运行一个有明确许可的原版组件，以及一个按论文重建的条件矩阵。两者有意共用明确请求的处理、可见菜单、平局规则和指令渲染。这里仅完成离线算法核验，未读取任何人的档案、抽取缓存、探针答案或留出结果，未运行语言模型。下文的数值都来自手制记录，不能用来给完整智能体排名。

| 对照名 | 真实运行的部分 | 另行制定的适配或省略 |
|---|---|---|
| `ix_memrl_value`，首要开源对照 | [MemRL 原版单步价值更新和候选排序](https://github.com/MemTensor/MemRL/blob/c1b322ca43de36ddf64c6712f89d0095bfc35ce0/memrl/service/value_driven.py#L25-L220) | 内存接口替换 MemOS，预先将每个可选设置视为一条候选。没有全文检索、生成、环境执行、探索或经验生成 |
| `ix_ievo_matrix`，机制对照 | [IEvoAgent 论文式 4、5](https://aclanthology.org/2026.acl-long.441.pdf#page=5)的二值特例，独立编写 | 类别、奖励矩阵、通用先验及累计范围均有变化。没有训练 KTO、判别答复错误、信息质量评分或迭代改写提示 |

这两项测的是**已核验反应如何更新一个有限菜单中的默认偏好**。[原有 PID 门控](B5.md)另测何时付出程序编辑成本。价值更新不能替代编辑器，两者也没有复现 LangMem 的文本优化工作流。

## 一　共同信息和比较边界

调用 `typed(readings, arm)`，arm 从 `ARMS` 选择。调用方必须只传探针之前的 `readings[:cutoff]`。返回标准字典 `{(domain, attribute): setting}`。输出可直接传给原 `obs.guide`。函数不接收当前探针、用户标识、真值、原对话、抽取的事实或未来行动。每次从空状态重放。不得把来自不同人物的前缀拼成一条历史。

1. 只读 `Reading.usable` 为真的条目，跳过临时设置。含非法枚举的有效记录会报错。有明确范围的情境分别更新，`unclear` 单列为 `any`，不推断它属于哪种场景。候选直接取 [R14P 公开菜单](../experiments/procedure_public/mempabench.py)，与正确选项无关。
2. `request` 是用户明确提出的选择。安装它并清空同一情境、同一属性中更早的反应统计，其他键保留。这里不会把请求伪装成先前行动获得奖励。此规则是两组共用的外层约定。后续不同设置获得确认仍可能替代先前选择，包括 `standing`。实验回放不应覆盖产品中用户显式锁定的偏好。
3. `accept` 和 `reject` 只分别给本次**实际记录的助手设置**记 +1 和 −1。不能把另一个没做过的设置直接记为成功。每项初始分数为零。取最高分，若所有分数均显著为负则清除该键。并列时仅保留仍位于最高分的现值，其他情况留空。绝对容差 $10^{-12}$。因此单次二选一拒绝可以让唯一未试选项胜出，三选一拒绝本身无法区分其他两项。
4. `requests_only` 单独复放外层明确请求。它用于检查到底有多少更新来源于隐式反馈，不加入两组正式读出。若前缀中没有符合条件的认可或拒绝，两组必与这个处理一致。即使有反应，后来同一键的请求也可能抹去所有差异。

**公平评估的单位。** 两组应复用同一抽取器产物、相同截点、菜单和下游读出，按原协议记录抽取与读出成本。两者的更新器自身均无需模型调用。每次读出前可同时记录有效认可数、拒绝数、最新明确请求后仍有效的反应数，以及两组与 `requests_only` 输出不同的键数。不能因无反馈而删去评分分母。如果看到两个表完全一致，读出差异无法证明算法更新能力。另应单列与上次历史动作相同的比例。旧策略收到的拒绝不会告诉我们另一策略实际上会收到什么反应。

## 二　MemRL 原版组件与数值核验

[Zhang 等，MemRL v2，2026-02-12](https://arxiv.org/abs/2601.03192v2)研究意图、情节经验和效用的组合。先按语义相似度召回，再依据价值等信号重排。利用环境结果更新被使用的记忆。此处每个可见情境及属性建一个独立小表，设置为该表的记忆键，所有候选相似度均置为 1。我们假设反馈应记到日志中的设置。原日志没有证明作答时检索过这条记忆。这个近似把研究范围缩小到了更新和排序。

按[论文第 3.2 节式 4 和附录 E.2 表 8](https://arxiv.org/html/2601.03192v2)取初值 0、学习率 0.3。官方 [RLConfig](https://github.com/MemTensor/MemRL/blob/c1b322ca43de36ddf64c6712f89d0095bfc35ce0/memrl/service/value_driven.py#L25-L42) 类默认学习率为 0.1，本文明确选择论文表中的值。单步折扣 $\gamma=0$，禁用探索，取一项。对实际设置 k 执行

$$
Q_k \leftarrow 0.7Q_k+0.3r,\qquad r\in\{-1,+1\}.
$$

其余设置原值保留，未出现动作不随日历时间衰减。第一次观测前没有可回写的资料。原仓库中存在[轻量选择入口](https://github.com/MemTensor/MemRL/blob/c1b322ca43de36ddf64c6712f89d0095bfc35ce0/memrl/service/memory_service.py#L682-L709)、[奖励更新入口](https://github.com/MemTensor/MemRL/blob/c1b322ca43de36ddf64c6712f89d0095bfc35ce0/memrl/service/memory_service.py#L770-L828)和[另一路混合重排](https://github.com/MemTensor/MemRL/blob/c1b322ca43de36ddf64c6712f89d0095bfc35ce0/memrl/service/memory_service.py#L1437-L1471)。此处只使用 `QValueUpdater.update` 和 `ValueAwareSelector.select` 返回的排序。共同平局与弃选规则可改变首项。没有运行混合重排或原论文的整套实验。

### 哪些原文与数值确实相同

[源代码](https://github.com/MemTensor/MemRL/blob/c1b322ca43de36ddf64c6712f89d0095bfc35ce0/memrl/service/value_driven.py)固定提交 `c1b322ca43de36ddf64c6712f89d0095bfc35ce0`。保留[原 MIT 许可](../experiments/implicit_control/upstream/LICENSE)和第 25–220 行，六个类或函数的实现完整保留。替换文件头的 MemOS 类型导入，使用隔离的随机数实例，裁去未用的整理器。离线运行时只向内存对象写入元数据，退出本次回放即丢弃。授权、完整文件及片段的哈希见[上游记录](../experiments/implicit_control/upstream/README.md)。

单独在隔离进程中执行核对过 Git blob 和 SHA-256 的**未裁剪原模块**。仅为 `MOS` 类型导入提供占位，另提供独立内存后端，不加载真实服务。对两个和三个候选分别穷举长度 1 至 4 的全部动作与认可/拒绝组合。每次记录原始最大项、排序、每项价值、更新项访问数、当次奖励与指数平均。浮点使用十六进制表示。时间戳排除，原组件探索率为零。将[原实现摘要](../experiments/implicit_control/reference.json)与适配器按照相同输入比较。

| 菜单尺寸 | 序列数 | 更新及重排次数 | 摘要一致 |
|---:|---:|---:|---|
| 2 | 340 | 1,252 | 是 |
| 3 | 1,554 | 5,910 | 是 |

该数值校验不包括语义检索、记忆构造、显式请求处理和实际用户获益。另用独立闭式计算在长度 0 至 4 的请求、认可和拒绝组合上核对完整包装，两种菜单共 8,936 个合成前缀，每个前缀都测试两组。

## 三　IEvoAgent 动态条件矩阵的二值特例

[Cai 等，ACL 2026 主会](https://aclanthology.org/2026.acl-long.441/)按上一答复的类别和下一次用户反应类型更新会话局部矩阵，结合通用反应矩阵，求尚未收到反馈的候选答复的预期奖励。原文另含候选生成、KTO 训练、信息质量和提示迭代。官方 [反馈表](https://github.com/Hualeez/IEvoAgent/blob/c37e2f6c4e6643302b15bd74277feb075dbd6a58/src/agent/memory/feedbackMatrix.py#L176-L201) 使用 12 种答复类别及 8 种反应。公开[更新逻辑](https://github.com/Hualeez/IEvoAgent/blob/c37e2f6c4e6643302b15bd74277feb075dbd6a58/src/agent/memory/feedbackMatrix.py#L232-L277)先对计数行归一再插值，[计算奖励前](https://github.com/Hualeez/IEvoAgent/blob/c37e2f6c4e6643302b15bd74277feb075dbd6a58/src/agent/memory/feedbackMatrix.py#L296-L337)还会将非空行重新归一。

官方版本 `c37e2f6` 的 [README 顶部](https://github.com/Hualeez/IEvoAgent/blob/c37e2f6c4e6643302b15bd74277feb075dbd6a58/README.md#L4)显示 MIT 徽章，[许可段](https://github.com/Hualeez/IEvoAgent/blob/c37e2f6c4e6643302b15bd74277feb075dbd6a58/README.md#L163-L165)仅提研究用途。根目录 `LICENSE`、`LICENSE.md` 和 `LICENSE.txt` 查询均为 404。此次未据此认定可以再分发源代码，只依论文公式和公开行为独立实现。

此处按设置分行，只保留拒绝和认可两列，累计期是同键上一次明确请求之后的前缀。原有用户反应分类器与通用矩阵都不适用于设置菜单，因此采用中性先验 $P_0=(1/2,1/2)$，奖励向量 $(-1,+1)$。参照[官方示例](https://github.com/Hualeez/IEvoAgent/blob/c37e2f6c4e6643302b15bd74277feb075dbd6a58/README.md#L56-L63)取 $\omega=.01$。[代理构造器](https://github.com/Hualeez/IEvoAgent/blob/c37e2f6c4e6643302b15bd74277feb075dbd6a58/src/agent/feedbackAgent.py#L321-L343)默认值为 .0001，[矩阵类](https://github.com/Hualeez/IEvoAgent/blob/c37e2f6c4e6643302b15bd74277feb075dbd6a58/src/agent/memory/feedbackMatrix.py#L181-L191)默认值为 .001，不能把示例参数说成唯一官方值。

$$
P_k=\operatorname{Norm}\left((1-\omega)P_0+
  \omega\operatorname{Norm}((n_{k,-},n_{k,+}))\right),
\quad
s_k=P_{k,+}-P_{k,-}.
$$

全零行内层归一仍为零。未观测项最终得 0，已观测项严格化简为 $\omega(n_{k,+}-n_{k,-})/(n_{k,+}+n_{k,-})$。在精确算术中任何 $0<\omega<1$ 都产生相同排序。这意味着**在本接口内，矩阵法恰好退化为按设置比较平均反应**。一条认可与一百条全认可得分相同。该对照保留了更新和期望奖励的计算，把结果称作完整 IEvoAgent 会夸大复现程度。

## 四　另外四个竞争方案为何未直接进入同一表

| 核验来源 | 需要的额外信息或运行机制 |
|---|---|
| [ReSpect，ACL 2025](https://aclanthology.org/2025.acl-long.1200/) · [官方项目](https://lil-lab.github.io/respect/) · [奖励解码代码，97b7230](https://github.com/lil-lab/respect/blob/97b7230289c99c87f8551bc6a0adfa64c27d5fb8/src/reward_decoder.py#L35-L121) | 多模态互动中的反应解码与重新训练，涉及部署、交互再收集及更新。仓库根目录三种常用 LICENSE 文件均未取得，未复制。把已核验的认可位当作完成了视觉语言模型训练会混淆问题。 |
| [PAHF，v1](https://arxiv.org/html/2602.16173v1) · [7a11213，MIT](https://github.com/facebookresearch/PAHF/blob/7a11213360a82d5f437a035e3a31c92d6307f8cf/LICENSE) · [行动前的澄清过程](https://github.com/facebookresearch/PAHF/blob/7a11213360a82d5f437a035e3a31c92d6307f8cf/agents/base.py#L81-L146) | 先询问，再依个体记忆采取行动，最后根据行动后反馈修订。离线前缀缺少系统另提问题后用户会给出的答案。已知正确设置不能拿来模拟该条件。 |
| [ReMe，Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.829/) · [任务记忆版 v0.2.0.6，Apache-2.0](https://github.com/agentscope-ai/ReMe/blob/v0.2.0.6/LICENSE) · [原版处理链](https://github.com/agentscope-ai/ReMe/blob/v0.2.0.6/docs/task_memory/task_memory.md#L36-L67) · [另核新版 de444d4](https://github.com/agentscope-ai/ReMe/tree/de444d45391034fb1701c69d69b6084fc0f181bb) | 从成功和失败轨迹提炼经验并验证，按任务召回、重排及改写，另有使用记录。Reading 没有经验文本、检索轨迹或真实任务执行结果。只套用频次统计会删掉大部分处理链。 |
| [TellOnce，v2](https://arxiv.org/html/2606.13174v2) · [实验仓库 abc78f7，MIT](https://github.com/YujunZhou/TellOnce_exp/blob/abc78f724b721da87dd1a33800b5659473fdcf14/LICENSE) · [实现 e92cdcc，MIT](https://github.com/YujunZhou/tellonce/blob/e92cdcc3b917baa163b15a267c9a48acfad9f72f/LICENSE) · [判定与应用规则](https://github.com/YujunZhou/tellonce/blob/e92cdcc3b917baa163b15a267c9a48acfad9f72f/lib/memory_upsert.py#L510-L531) | 纠正需要提炼成有作用域、例外和检查方式的规则，再在执行与交付时核查。仅把最后一个明确请求写入表无法体现编译和执行检查。 |

## 五　可被复查的失败与命令

在二选一菜单中，历史仅展示 A。先连续 20 次认可，接着 k 次拒绝。未展示 B 的分数始终为 0。MemRL 对 A 的价值为 $(2-0.7^{20})0.7^k-1$，第 2 次拒绝后首次为负。矩阵组在第 20 次后平局保留 A，第 21 次才改为 B。若拒绝只有两次，接下来又认可，价值组会从 A 改为 B 再回到 A。矩阵组一直保持 A。另一方面，三次认可后两次拒绝与完全相反的次序具有相同计数。两种次序使价值组分别选 B 和 A，矩阵组都选 A。**这些对照没有真值标签。** 反转、短暂波动及同一事件的重复表达可能有相同的前缀，不能给更快或更慢的切换直接判胜。

在仓库根目录执行，Python 3.12.10、标准库、离线 CPU。入口导入项目原始的枚举和校验函数。未修改依赖。

~~~sh
python -I -B -S experiments/implicit_control/test_policy.py
python -I -B -S experiments/implicit_control/parity.py
~~~

测试覆盖两组完整包装、原始 `verify` 入口、历史重放、删除后重建、隔离、事实不入更新器、最大菜单和数值核验。全部 11 项通过。42 个情境与属性键都选用最长合法设置时，原始指南为 1,930 字符，低于 2,400 上限。核验脚本还可通过 `--official-source` 接收锁定原文件，校验字节，不执行该输入。正式比较仍需在相同读取预算下单独运行，按 [R14P 原有评测](R14P.md)报告总选择、跨情境配对和偏好变化配对。
