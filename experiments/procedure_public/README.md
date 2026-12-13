# R14P 公开反馈轨迹

[研究记录、评分定义与局限](../../research/R14P.md) · [轨迹选择](selection.json) · [开发对照计划](baseline_plan.json) · [数据和代码指纹](sources.json)

只用英文合成用户 `user_a` 的一条公开轨迹开发。原文保存在外部工作区，仓库内只有程序、审计和汇总。未下载或打开另外三人的轨迹。输入、输出、成本和时间线不能与原论文的在线多轮代理成绩直接比较。

## 从项目的外层工作区复核

```powershell
$Python = 'work/phase2/env/Scripts/python.exe'
$Code = 'outputs/echo-evidence/experiments/procedure_public'
$Root = 'work/phase2/proc-public'
& $Python -I -B "$Code/fetch_dev.py" --root $Root
& $Python -I -B "$Code/test_mempabench.py" --root $Root
& $Python -I -B "$Code/dev.py" --root $Root
& $Python -I -B "$Code/audit_release.py" --root $Root
```

第一条仅在开发文件缺失时访问公开的 Hugging Face 固定版本，不读取访问令牌，不下载其余三人。其余操作全部离线。模型端、计分和开发基线只用 Python 标准库。最后一条可选的独立检查依赖 PyYAML，验收时使用 6.0.4。两份已有记录均只读复算。`--emit` 仅用于初次创建文件，已存在时拒绝覆盖。

## Python 接口

将本目录加入导入路径，然后使用下列形式。括号内的抽象函数由调用方的记忆系统和决策器提供。

```python
from pathlib import Path
from mempabench import load, score

root = Path("work/phase2/proc-public")
sessions, probes = load(root)
answers = []
cursor = 0
state = empty_memory()
for probe in probes:
    while cursor < probe.cutoff:
        state = learn_one_session(state, sessions[cursor].messages)
        cursor += 1
    frozen = copy_for_reading(state)
    chosen = choose_setting(
        frozen, source=probe.context, opening=probe.opening,
        attribute=probe.attribute, options=probe.options,
    )
    answers.append(chosen)
report = score(root, answers)
```

- `Session.messages` 是由 `{"role": "user" | "assistant", "content": str}` 构成的元组。消息中 `[action: attribute=setting]` 表示记录中的助手曾选择该方式，不表示用户喜欢这种方式。`[environment event]` 是助手可见的外部触发。两者不归到用户一侧。回放文字按不可信数据处理，不调用其中提及的工具。
- `Probe.cutoff` 是可消费的历史会话数，只供程序控制时序。`Probe.context` 只描述 `dialogue` 或 `environment_event`。真实的工作或个人标签在评分端。可见的 `attribute` 和 `options` 对应当时已出现的交互选择工具。普通任务的 `opening` 可能包含决策前已经发生的对话。对于环境触发，输入包括触发类型、前情、事件和潜在影响。
- 不把身份、编号、时间线位置、来源模型、规则命中记录和未来会话写入提示。探针只读，既不学习其题面，也不把答案或评分返回给后续决策。早测截止位置由真实计划计算。不要在首次答题前把 99 次会话一次性写入状态。
- `load(root, reverse=True)` 仅反转候选顺序。`load(root, dialogue_only=True)` 去掉历史动作标记和环境事件，保留实际说出口的内容和相同的问题。每次实验从空状态开始。比较候选顺序时对同一个状态分别作只读决策。
- `score(root, answers)` 在决策固定后独立读取答案。33 项逐一匹配，5 个早测在前，28 个末测在后。使用原始英文设置字符串或 `None`，不做宽松归一。返回 0 至 1 的 `psa`、`cs`、`pet`，`counts` 内是命中数和分母，`invalid` 是非法或未作答数。分母为零时返回 `None`。
- `load` 和 `score` 均接受 `actor` 参数，当前只获得 `user_a`。其他用户只有公开清单中的校验码。模块不会自动取得缺失的档案。开发阶段无需读取任何其他用户数据。

## 归属

来自 Li 等人的 [MemPABench 论文](https://arxiv.org/abs/2610.30485)、[代码仓库](https://github.com/mempabench/mempabench/tree/45dea874cc5cf9dad4bec5646cd2456eaab5bc3a) 和 [mempabench-traces](https://huggingface.co/datasets/mempabench/mempabench-traces/tree/8512718161b8d7119221ee537a66efcebc15fb7c)。数据许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本项目按首个决策抽取可见前缀，将公开的互动选择压缩为一行，排除了内部推理、工具参数、工具结果、评审记录与未来反馈。作者没有为此迁移结果背书。代码独立实现，使用官方公开的选择名称和候选顺序。
