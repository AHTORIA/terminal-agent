# R14P 阶段 A 的离线反馈来源诊断

本目录只用于已经完成的单个公开合成开发轨迹。数据来源、假设与数值见 [R14_ATTRIBUTION.md](../../research/R14_ATTRIBUTION.md)。所有检查使用标准库，不联网、不运行模型、不写缓存。脚本不会搜索同级目录，不接受其他参与者。

## 一条命令复核

在仓库根目录使用 Python 3.12。`PUBLIC_ROOT` 指仅需含 `user_a.tar.gz` 的公开归档目录。`V2_RUN` 指原始已验收运行目录 `r14p-user_a-q4-v2`。`FROZEN_SOURCE` 指阶段 A 对应源码根目录，使用版本 `34582be` 的冻结文件。三个变量都指向既有本地材料，不能由公开聚合结果还原它们。

```powershell
python -I -B experiments/feedback_diagnosis/reproduce.py --root "$env:PUBLIC_ROOT" --run "$env:V2_RUN" --snapshot "$env:FROZEN_SOURCE"
```

复核按顺序在独立进程执行 7 项小算例、无标签预测冻结、主计分和补充计分。标准输出仅有完成消息和三个文件指纹。源码版本或已验收输入不匹配时立即停止，禁止悄悄改用更新版本。独立执行 `checks.py` 时只需 `--snapshot`。`predict.py`、`score.py` 和 `supplement.py` 均接收与 `reproduce.py` 相同的三个参数，只将计算结果送往标准输出。

## 允许的材料

- [阶段 A 的 13 种实际方法](../../results/r14p/r14p-user_a-q4-v2-A.json)，固定完整文件哈希。预测程序只投影来源配置和已发布的试次校验码。
- 原运行目录内的 `verified.json`、99 个 `signals/NNN.json`，以及阶段 A 固定白名单中的 13 个 `predictions.json`。不读取任何读者请求缓存、编辑记录、其他方法或其他运行。
- [模型判读一](../feedback_annotation/rater_a.json)和[模型判读二](../feedback_annotation/rater_b.json)来自同模型族，仅用于敏感性分析。
- 每次加载归档固定使用公开合成 `user_a` 和原程序的签名检查。官方计分标签只能在全部预测复核一致之后被读取。

## 输出

- [PROTOCOL.md](PROTOCOL.md) 记录检查分项输出前的诊断预案。[IMPLEMENTATION.md](IMPLEMENTATION.md) 在检查无标签结构后补足实现约定。
- [FREEZE.json](FREEZE.json) 封存无标签预测集合及程序指纹。[aggregate.json](aggregate.json) 为主计分。[supplement.json](supplement.json) 单列观察主计分之后增加的分析。均无逐题响应。
- 配对表字段 `first_only`、`second_only` 表示只有前者或后者正确。`same` 为相同动作数，可能同时答错。`covered` 指回退前有明确设置的题数，`changed` 是回退后改变原选择的题数。`fraction_at_least` 包含并列，用于描述特定打乱规则下的尾部比例。
- `primary` 固定 none 预测域，有同域值先用同域，缺失才用 any，仍缺失就回退至 none 选项。`reported` 使用实际引导后声明的领域。`gold` 是评分端按官方目标域选取已冻结的两个候选，仅作诊断。`pooled` 跨域合并输入再计算，`fill` 保持原域先后次序并在缺失时允许单一异域候选。
- 答案归档、模型检查点和运行缓存均未纳入这份交付。缺少本地原运行时可以阅读聚合结果，但无法独立重建每条真实模型读出。
