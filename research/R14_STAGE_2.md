# R14P 第二阶段开发结果

2026-12-13。仅一名公开合成人物 user_a，非真人，固定前缀离线回放。真实本地 Qwen3-4B-Instruct-2507 Q4 和 [LangMem 0.0.30 官方实现](LANGMEM.md)。保留[原 23 组及故障定位](R14_STAGE_1.md)，本页只汇总新的 35 组。没有线上推理或人工裁判。请同时阅读[评估适配与局限](R14P.md)、[读写调整](R14_V2.md)和[共同输入诊断](R14_ATTRIBUTION.md)。

## 结果与失败记录

[完整表](../results/r14p/r14p-user_a-q4-v2-D.md) · [可机读记录](../results/r14p/r14p-user_a-q4-v2-D.json)。四个开发检查点 A 到 D 共用一个计费目录。不得把先前的 13、17、30 组累加到本次结果。99 个会话，33 个探针，两种排列，一次提取 256 token，一次编辑 1,536，一次选择 160。35 个条件共 2,310 次逻辑选择机会，只对完全相同的请求复用结果。计量来自 1,774 次不同 HTTP 尝试，有 1,765 次提供完整用量。实计 1,356,569 个输入和 231,167 个输出 token，请求耗时之和 3,684.400 秒，不含启动和空闲时间。硬件、服务上下文、密钥禁用及失败计入规则沿用上一阶段。

| 输入与更新 | 末测正序／反序 | 成对跨域正序／反序 | 算法更新尝试／失败／改变 | 逻辑 HTTP 调用 |
|---|---|---|---|---:|
| 无长期状态 | 13／11 | 0／1 | 0／0／0 | 66 |
| 只读已执行动作 log_last | 21／19 | 0／0 | 0／0／0 | 66 |
| 只读已执行动作 log_bm25 | 20／17 | 1／1 | 0／0／0 | 66 |
| 真实提取＋最近可用设置 last | 23／23 | 0／0 | 无模型编辑 | 165 |
| 同一提取＋候选 k_advice_fast | 21／21 | 0／0 | 无模型编辑 | 165 |
| 同一提取＋投票 vote | 21／21 | 0／0 | 无模型编辑 | 165 |
| 同一提取＋两种论文规则适配 ix_memrl_value / ix_ievo_matrix | 各 20／19 | 0／0 | 无模型编辑 | 各 165 |
| 原轨迹普通改写 plain7 | 21／17 | 0／0 | 15／0／12 | 81 |
| 原轨迹官方 Prompt Memory | 10／10 | 0／0 | 15／1／10 | 81 |
| 原轨迹官方 Gradient | 17／15 | 0／0 | 15／8／6 | 113 |
| 原轨迹官方 MetaPrompt | 13／11 | 0／1 | 15／15／0 | 139 |
| 统一反馈＋普通改写 | 13／11 | 0／1 | 15／15／0 | 180 |
| 统一反馈＋官方 Prompt Memory | 18／18 | 0／0 | 15／1／13 | 180 |
| 统一反馈＋官方 Gradient | 11／9 | 0／0 | 15／7／8 | 217 |
| 统一反馈＋官方 MetaPrompt | 13／11 | 0／1 | 15／15／0 | 240 |
| 反馈误差累积触发＋官方 Prompt Memory | 20／21 | 0／0 | 4／0／4 | 169 |

末测分母 28，真正上下文不同的只有三对。改变次数指存下的策略字符串改变，不代表改变正确或执行生效。B5 两种研究方法是规则级适配，触发式方法由本项目组装；仅优化器本身采用官方代码。无额外模型编辑的条件仍执行了确定性状态更新。前 99 次提取在所有使用它的方法上按逻辑计入。相同输入组内比较可以识别替换更新规则后的净差，原轨迹和统一反馈两组之间的变化还包含输入结构、丢弃记录和调用成本。

* **最朴素的强对照仍有价值。** last 的末测胜过更复杂的 k_advice_fast 两题，差异全在两个领域要求相同选项的属性。vote 正反序也都是 21。不能宣称候选更优。即便没有显式使用回话，只以日志中助手的动作预测下一次，低预算也可获得 21／19。行为日志来自原评估策略，可能带有过去的学习结果。
* **更新成功并不等同于有效。** 原轨迹 Prompt Memory 改了十次仍低于无长期状态组。换成统一反馈，13 次改变，对 28 个末测答对 18 个，但同预算讨论必须列出 99 次额外提取。统一反馈的普通改写 15 次全部因输出长度失败。Gradient 在原轨迹下有 8 次超过 2,400 字符上限，在统一反馈下出现 7 次 HTTP 错误。不能以替换后的设置覆盖原始记录。
* **原生同步反思的工程限制仍在。** 两套五步 MetaPrompt 共 30 个窗口没有一次写入。统一反馈版实际完成 75 次请求，均有计量，15 次 IndexError。原始轨迹版 13 次 IndexError 加 2 次 HTTP 400。从 [V1 故障路径](R14_OPTIMIZER_AUDIT.md)提出“反思过长引发截断链”这一待检验解释。当前数据不能证明库、模型和服务中哪一方单独导致故障。后续按[开发记录](R14_V3_DEV_PLAN.md)评估缩短反思并统一放宽容量，保留默认配置。
* **统计单位。** 两个顺序、33 个探针与 99 个会话均依赖同一人物，不能按独立样本做显著性声明。32 种设置、标注的符号及所用问答均不提供长期真人福利的证据。固定日志不会因为模型的新选择产生相应的用户反应。

## 复现口径

取未改动源代码快照 34582be 的程序目录、依赖锁与 core，按 [R14P 第二版](R14_V2.md) 准备本地后端。只使用开发档。工作区外用全新目录，程序在首次请求前校验本地模型、服务器、库和可见输入。分四次只增加方法，后续运行加 --resume。Windows 下可用以下 PowerShell 参数，$server、$model、$data、$dir 分别指可执行文件、模型、下载目录、新实验目录。需要与开发相同的 lm-lock 环境。$dest 为新评分路径。

~~~powershell
$groups = @(
"none fewshot facts ix_request last point k_scope0 k_advice k_commit k_carry k_advice_fast ix_memrl_value ix_ievo_matrix",
"plain7 prompt_memory7 gradient7 metaprompt7",
"log_last log_majority log_bm25 log_ctw log_pa log_pa_lag last_global vote batch delete integral derivative cusum",
"signal_plain7 signal_prompt_memory7 signal_gradient7 signal_metaprompt7 pid_prompt")
$all = @()
$resume = @()
foreach ($group in $groups) {
    $a = $group.Split(" ")
    python -I -B experiments/procedure_replay/replay.py --server $server --model $model --root $data --out $dir --actor user_a --observer anchored --reader menu --budget native --output 1536 --arms @a @resume
    if ($LASTEXITCODE) { throw "Replay failed" }
    $all += $a
    $resume = @("--resume")
}
python -I -B experiments/procedure_replay/score.py --actor user_a --root $data --run $dir --out $dest --arms @all
~~~

验证已存档表时，从有该文件的当前研究分支运行 python -I -B -S experiments/procedure_replay/table.py r14p-user_a-q4-v2-D.json。这个步骤仅检查表与导出的一致性。独立重算评分还需要逐请求本地缓存；它含数据集原文和模型返回，不随代码再分发。没有原缓存时重新推理，不能承诺设备差异下所有样本逐字节相同。
