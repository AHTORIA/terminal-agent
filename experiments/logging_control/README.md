# R14_LOG　不读取后续反应的动作模仿对照

[开发前约定](PLAN.md) · [偏好与原投影结果](dev.json) · [看到结果后的追加检查](SENSITIVITY.md) · [压缩与顺序诊断](sensitivity.json) · [严格前缀结果](strict.json) · [研究报告](../../research/R14_LOG.md)

只使用 MemPABench 的公开模拟开发轨迹 `user_a`。所有步骤离线，只有标准库及仓库内现有代码。没有下载器、模型调用或其他用户选择器。直接选项和共享读者对相同指导语的响应是两个实验。本目录只提供并验证前者和共享读者的输入。

## 复算

在仓库根目录运行。按 [procedure_public 原采集说明](../procedure_public/README.md) 已取得的文件默认为 `../../work/phase2/proc-public/user_a.tar.gz`。可显式传入包含同一 SHA-256 文件的 `--root` 目录，不递归枚举，也不寻找其他用户包。

```powershell
$python = "../../work/phase2/env/Scripts/python.exe"
$dir = "experiments/logging_control"
& $python -I -B "$dir/test_policy.py" -v
& $python -I -B "$dir/evaluate.py"
& $python -I -B "$dir/sensitivity.py"
& $python -I -B "$dir/strict.py"
& $python -I -B "$dir/compare_dev.py"
```

- 15 项合成测试无需数据，包含用有理数逐树积分核对 CTW、手算 PA-I、BM25 一致性、条件排列分布、伪标记、跨人重置、末段压缩干扰、未来注入和禁止评分器访问。
- `evaluate.py` 先固定全部预测及输入干预，再调用相同 `mp.score`。它还复算完整会话压缩投影下的代理动作诊断。这个投影可受后续文字长度影响，严格时间结论请看 `strict.py`。
- `sensitivity.py` 不请求任何偏好答案。对实际日志动作，比较先截再压、移除文本以及去掉常数项的结果。保留每个属性的动作频数和对应文字位置，枚举每个属性内部排列并卷积，避免把常见动作记作时序效应。
- `strict.py` 只用第一个动作之前的原始消息分配字符预算，当前和全部过往会话都重新投影，动作本身单独记录。重跑六种在线预测和精确条件排列分布。
- `compare_dev.py` 在相同压缩输入上与原公开动作基线逐题对齐，并重复测量直接决策时间，不读取偏好答案。
- 默认逐字段核对固定结果，包括相关脚本、压缩和来源摘要。只有创建新研究记录才需 `--write-dev`，目标存在会报错。所有原始轨迹、提示文本、逐步动作与问题级选择均不写入产物。

## 共享接口

复用现有 R14P 读者脚本的正常导入路径，将 `experiments` 和 `experiments/procedure_replay` 放入模块搜索路径。先加载共享 `interface`。示例假设调用者已持有 `sessions`、`probes`，且二者属于同一个人。

```python
import interface as obs
from logging_control import policy

for q in probes:
    views = tuple(obs.compact(s) for s in sessions[:q.cutoff])
    for arm in policy.ARMS:
        action = policy.decide(arm, q, views)
        text = policy.guide(arm, q, views)
        assert action in q.options and 0 < len(text) <= obs.MAX_GUIDE
```

`policy.py` 不加载档案、评分器、模型或用户配置。它按相同属性的历史声明重算状态，无全局缓存。前缀长度不符即报错。 `guide` 从调用者已经加载的共享模块获取 `obs.guide`，仅生成当前属性的 `any` 默认值，不复述历史，也不持久化任何偏好。没有先例时直接选项按字符串排序取首项，指导语为 `obs.BASE`。正式 33 次开发探针都有先例。

| 键 | 可用信号 | 平分处理 |
|---|---|---|
| `log_last` | 同属性最近动作 | 无 |
| `log_majority` | 同属性动作频数 | 取最近出现的并列项 |
| `log_bm25` | 当前开场与历史第一动作前的用户或环境文本，取最高相似记录的动作 | 取最近记录，零重合也适用 |
| `log_ctw` | 同属性动作序列，二阶上下文树后验预测 | 1e−12 内按字符串升序 |
| `log_pa` | 动作前词频特征，在线多类 PA-I | 同上 |
| `log_pa_lag` | 前者再加入同属性上次动作 | 同上 |

这些方法学习或复用的是旧代理的行为。用户反馈可能早已影响旧代理，也可能在新请求中明说，故本实验不能恢复“从未收到反馈的代理”会怎样行动。
