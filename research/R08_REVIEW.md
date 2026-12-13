# R08 · 最终问答的离线复核和运行说明

本次复核沿用 [R08 原登记](EXPERIMENT_REGISTRY.md#r08--locomo-最终问答与证据的配对转移) 和 `a31a033` 的[读者](../experiments/locomo_reader.py)及[评分器](../experiments/locomo_qa_score.py)。初次复核时两个读者各有 0/8,113 份真实回执。此前完成了检索和解析器测试。本次增加全量模拟对照、断点恢复试验和独立汇总，未启动模型。以下检索与恒定回答数据均可在推理前重算。

## 哪些结论已有证据

|预先指定的比较|答题数|有标注|完整命中|在左侧新增 / 丢失 / 持平|提示相同|
|---|---:|---:|---:|---:|---:|
|mini 对 rrf，类别 1–4|1,540|1,536|961 对 819|168 / 26 / 1,342|5|
|bounded 对 expanded，多证据|409|409|81 对 86|4 / 9 / 396|235|

表中完整命中逐题核对五个返回位置对应的原始对话行号。仅证据分析排除 4 道无来源题。第一项能否改善 F1 仍需实测。第二项要求完整命中与作答同时改善。前一条件已经失败，即使 F1 上升，也应记录这项联合假设未成立，继续按计划测量实际回答。

第五类 446 题的“未提及”有 214 次在 A、232 次在 B。无效短回答如 `X` 按原解析器被当作 B，恒定选 B 能得 232 分。保留报告中的 `invalid_short` 和 `invalid_short_successes`。始终回答“未提及”的无模型对照在全量 F1 为 0.232967，在类别 1–4 仅为 0.010826。无历史的真实读者另设 `none` 臂。禁止用第五类分数或检索成绩代替非对抗问答结果。五条原句的单题实验无法证明多轮陪伴质量。

## 材料和成本

* Python 3.12，依赖见 [experiments/requirements.txt](../experiments/requirements.txt)。本次验证了 httpx 0.29.0、NumPy 2.5.5、SciPy 1.18.1、NLTK 3.10.4、rank-bm25 0.2.2、regex 2026.12.10 与 ijson 3.6.0。保持仓库声明的 LF 换行。
* 私有目录 `$phase/public` 含有按许可取得的 `locomo10.json`。其下的 `reference` 需有 `gpt_utils.py`、`evaluation.py`、`run_retrieval.py` 和 `eval_utils.py`。后两个是原评分器的共用依赖。本脚本无下载逻辑。只使用 LoCoMo 数据。
* `$phase/runs` 需有 `r03-dense-locomo/group-0000.json` 至 `group-0009.json` 和 `r04-locomo/scored/predictions.json`。先核对仓库归档的 [R03](../results/r03-dense-locomo/summary.json)、[R04](../results/r04-locomo/summary.json) 摘要及 11 份缓存，再验证全部提示、顺序、代码和位置绑定。计划 SHA-256 为 `88c784002e541ab54964df1832d3b67e37f0b430d1ac94e3e7e5f23d8fb4edfb`。重建缓存时若耗时字段不同，逐文件散列也可能不同。应保留差异，另外核对候选、顺序和计划，不能直接当成原运行。
* 主读者为 [Qwen2.5-1.5B](../results/r01-base-s/summary.json)，再用 [Qwen3-4B](../results/r01-base-b/summary.json) 验证敏感性。提供两个本地 GGUF、同版 llama-server 及其运行库。初次离线复核只确认路径和文件大小。带模型参数的 `check` 和每次 `run` 都按上述 R01 记录流式核对两个模型与服务程序的散列。该校验不涵盖动态链接库或驱动版本。
* 每读者五臂，顺序为 none、rrf、mini、expanded、bounded，各 1,986 题。9,930 个逻辑位置按完全相同的消息合并为 8,113 个请求，节省 1,817 次。每读者去重后的提示共 9,009,331 个 UTF-8 字节，最大 2,116 字节。温度 0，种子 1729，每次最多 32 个输出 token。每读者上限 259,616，两读者正常运行共 16,226 次、519,232 个输出 token。输入验收上限是每次 11,999 个 token，每读者合计 97,347,887。这是程序边界，实际输入、输出和时间从 HTTP 回执统计。失败调用和明确重试另记，外部中断次数不可预知，不能承诺固定的总运行时间。
* 此次复用排名无需重新运行检索器。按 [R03 实现](../experiments/public_retrieval.py)，mini 在共享 RRF 排名上每题额外计算 20 个 MiniLM 问答候选对，共 39,720 对。R04 缓存的 385,661 次样本计算覆盖整个面板，不能全部算为 bounded 相对 expanded 的增量。读者去重节约也不能抹去前置检索开销。

## 操作

从仓库根目录运行。调整 `$phase` 与本地 Python 路径即可复用其他工作区。材料备齐后，`exercise` 一条命令即可完成离线计划重建和评分交叉核对。该模式使用合成回复，输出仅有一致性结果。无需模型的恢复测试可单独运行。

```powershell
$phase = '../../work/phase2'
$py = "$phase/env/Scripts/python.exe"
$r = 'experiments/reader_audit/run.py'
& $py -I -B -X utf8 $r exercise --phase $phase
& $py -I -B -X utf8 experiments/reader_audit/test_receipts.py
& $py -B -X utf8 experiments/test_locomo_qa.py
```

将三个环境变量设置为上述本地文件的完整路径。先检查二进制，再在 GPU 空闲时执行 `run`。只有该模式启动本机服务，沿用冻结的单并发、12,288 上下文和 6 个服务线程，串行执行主读者和迁移读者。其余模式禁止 Python 发起连接或子进程。两模型均完成后统一评分。

```powershell
$binary = @('--primary', $env:R08_PRIMARY, '--transfer', $env:R08_TRANSFER, '--server', $env:R08_SERVER)
& $py -I -B -X utf8 $r check --phase $phase @binary
if ($LASTEXITCODE -ne 0) { throw 'R08 preflight failed' }
& $py -I -B -X utf8 $r run --phase $phase @binary
if ($LASTEXITCODE -ne 0) { throw 'Inspect R08 status before recovery' }
& $py -I -B -X utf8 $r score --phase $phase
```

私有输出默认位于 `$phase/runs/r08/{primary,transfer}`。可用 `--root` 指定另一个仓库外位置，所有命令保持一致。原始题文、模型回复、调用日志与逐题文件只在许可范围内留存，禁止随仓库发布。离线查看状态可运行 `& $py -I -B -X utf8 $r status --phase $phase`。

## 恢复和判读

原读者每 25 个回执封一批，每模型共 325 批，末批 13 个。批内中断可能重发 1–25 次。新增 [逐请求日志](../experiments/reader_audit/receipts.py) 在发送前、接收核对后分别追加并同步到磁盘。日志与同一模型的配置和原批次互相校验。已收妥但还未封批的回复可直接重建批次。正常恢复重用相同 `run` 命令，已完成的读者跳过。锁仅约束使用同一输出目录的执行进程。

若状态出现 `uncertain`，有一条意图记录缺少有效回复。先保留证据、确认旧进程结束并核对成本。如确定要重试，只针对对应的 `--profile primary` 或 `--profile transfer` 加 `--retry-id` 和状态给出的完整标识。每次明确重试最多增加一次传输，先前无法确认的次数计入 `earlier_unresolved`。残缺日志行、散列或批次冲突会停止恢复，需独立核查原件。日志散列能发现不一致，无法代替外部签名或防止掌握整个目录的人重写历史。

保留 `scores/summary.json`、`numeric.json` 和 `review.json`。原评分器逐行对照上游实现，[独立程序](../experiments/reader_audit/independent.py) 从日志重新解释选项、按来源 ID 重算证据、用固定上游函数复算 F1，核对 5 臂各分组、恒拒答、物理与逻辑成本及两项主检验。沿用 10 个对话块、10,000 次整块重采样、忽略平局的双侧精确符号检验和每个读者两项比较的 Holm 校正。输出中的 `direction_met` 仅表示方向条件，须同时报告效应量、区间和校正后的 p 值。两个读者的结果单列，同一批题不能作为两个独立样本合并。预先记录的全部方法和分母均保留。
