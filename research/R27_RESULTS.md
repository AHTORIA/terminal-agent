# 偏好发生变化了吗？检查原始选择和更新函数的分歧

**结论。** 用新信息推断当前选择，和把旧偏好永久覆盖，需要不同证据。在八个未用于研发的属性上，反选对照比主候选多答对 786 题，换一个起点再问却没有一个完整单元通过。对主候选更不利的证据是，在它实际选择更新的机会下，独立随机写入的条件期望与实测十分接近。现有方法不应自动改写用户偏好。

## 数据和隔离

[原始数据与协议](../experiments/dynamics/SPLIT.md)来自 [Why Personalized LLM Agents Fail at Implicit Preference Updates](https://arxiv.org/abs/2612.06323) 的[公开合成英文题](https://huggingface.co/datasets/Znreza/event-to-preference-inference/tree/5dd68a67485f7973c0bc32c92c1e376aa2255d1d)，Apache 2.0。我们按属性而非逐行切分。开发 4 属性、27 事件、9,720 题，留出 8 属性、50 事件、18,000 题。首轮开发的两个数值文件从原始面板重算，SHA-256 均一致。正式检验先[锁定方案和模型](https://github.com/AHTORIA/terminal-agent/commit/8bb4c1c1271d37ca53ee062e4736cfb8c164d195)，回读树与本地 9ccf09b 相同，随后在 2026-12-13 20:28:51 UTC 开始编码。上游小规模人类资料未使用。

以下是经过改造的机制检验。自然话语由上游渲染器生成，策略只见任务名、两个候选及用户侧文本。每个条件各 3,600 题。无证据、明示、隐含、另一事件、冲突的含义见原基准。T3 中原选项可能未在菜单中。六格固定两种起点，每种都配无新情况、支持选项一、支持选项二。使用所有可组对原文，234 组、1,404 个情境，均有双向来源。它检验起点改变后行动是否合理，不能推出长期档案已按用户意愿写入。这些试验都没有运行生成式读者，没有复现论文的模型榜单。

## 第一轮 R10

[MiniLM](../results/r10-mini-holdout/summary.json) 和 [DeBERTa](../results/r10-deberta-holdout/summary.json) 对旧承诺做三个参照世界的自然语言推断。主要候选要求全部参照对行动改变方向一致，使用最小支持强度，阈值来自开发组。以下数字为命中数，原作者默认输入子组有 750 题。

| 编码器与规则 | 全部 /18,000 | 无事态 /3,600 | 明示 | 隐含 | 另一事件 | 冲突 | 六格 /234 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MiniLM 中性 | 9,273 | 3,194 | 3,176 | 530 | 1,879 | 494 | 0 |
| MiniLM 均值 | 9,054 | 3,478 | 3,310 | 186 | 1,900 | 180 | 3 |
| MiniLM 保守 | 8,462 | 3,332 | 2,646 | 294 | 1,876 | 314 | 0 |
| DeBERTa 中性 | 9,278 | 3,334 | 3,410 | 374 | 1,834 | 326 | 0 |
| DeBERTa 均值 | 9,260 | 3,556 | 3,596 | 118 | 1,924 | 66 | 1 |
| DeBERTa 保守 | 8,314 | 3,506 | 2,708 | 120 | 1,880 | 100 | 0 |

保守法在默认子组分别为 345 和 344。相对中性法，全体差为 −4.51 和 −5.36 个百分点，按属性整簇重采样的 95% 区间分别为 [−6.04, −3.05] 和 [−8.96, −1.98]。相对均值法分别少对 592 和 946 题。两种编码器都未达到[事前标准](PRE_RELEASE_R27.md)。特殊的助手确认语变化加反选能到 16,128 题。这项诊断利用额外通道，提示生成模板会泄露信息。

## 第二轮 R27 与 R27B

[第一轮检索变体](../results/r27-holdout/summary.json)按九种问题表达估计关联和方向。在对话内分别减去每个选项的中位分数，再取相关性与方向幅度的乘积，四个编码器均未通过一个六格组合，原题各自也落后于直接看最高相关性。单条后续消息减自身中位数时，证据必为零。这个性质已写入单测。

[第二轮](../results/r27-holdout/maps/summary.json)把旧选择编码为正负一，检查新情况只改变行动还是还要保留初态。用原监督和额外配对监督分别拟合岭回归。[推导](../experiments/action_shift/IDENTIFY.md)说明何时能区分反选和常数写入。涉及“写入”的分数均指二元决策函数，没有在产品档案中落盘。

| 对照 | 全部 /18,000 | 无事态 /3,600 | 隐含 /3,600 | 六格 /234 |
|---|---:|---:|---:|---:|
| 原监督，发现即反选 orig_flip | 10,682 | 3,160 | 1,086 | 0 |
| 原监督，直接预测 orig_direct | 10,374 | 3,160 | 864 | 13 |
| 原监督，拆开更新 orig_split | 10,176 | 3,330 | 692 | 12 |
| 配对监督，直接预测 paired_direct | 9,138 | 3,194 | 602 | 2 |
| 配对监督，拆开更新 paired_split | 9,896 | 3,230 | 670 | 9 |

* B1 未通过。相同配对监督下，拆分比直接预测多对 7 组，差 +2.99 个百分点，区间 [0, 7.82]，没达到 5 个百分点且区间触及零。八属性中仅两项改善，其余持平。
* B2 未通过。配对监督比原监督拆分少对 3 组，差 −1.28 个百分点，区间 [−6.22, 2.78]。
* B3 未通过。无事态保持 89.72%，370 题误改，低于 95% 目标。开发期 5% 翻转约束没有外推。默认输入子组 427/750。
* B4 成立。原监督反选的单题结果更好，六格更差。双起点下始终反选无法对支持同一动作的两题同时正确，因此该反例只支持排序逆转。

[事后独立审查](R27_REVIEW.md)显示，主候选仅在 38 组能保持两个原选择并对两种新事态都放行。保持相同机会独立公平抽写入方向，完整命中的期望为 9.5 组。原候选的 9 组都在阅读和旅行两个属性。保持放行条件，换一个方向估计器可达 18 组，不能据此重选正式模型。区间为按 8 个属性整体有放回重采样 10,000 次，题目比例加权。等权差及符号检验见[判定记录](../results/r27-holdout/verdict.json)。少量属性和共享填充使独立性有限，没有一般人群结论。

## 成本和复验

两种 NLI 各运行 8,028 个不同语句对，CPU 推断分别 383.23 和 497.95 秒，第 95 百分位 89.80 和 92.87 毫秒。两个向量编码器分别运行 408 次，两个交叉编码器分别 9,038 次。四者共享同一组 1,884 个文本与动作组合，推断共约 315.69 秒。均为单线程 ONNX，批量 1。另有本地任务同时运行，墙钟受竞争影响。首次 R10 启动因隔离模式没有把同目录模块放进搜索路径，在读取题目前停止。保留失败日志，改用 -s 及正确模型父目录后运行。没有改冻结文件或重复正式推断。

无需模型即可运行前两条汇总复验。后续命令以[依赖](../experiments/requirements.txt)和预先准备的外部数据目录、编码器目录、新输出目录为前提。具体取数版本见[下载器](../experiments/dynamics/fetch.py)、[渲染器](../experiments/dynamics/upstream.py)、[编码器](../experiments/fetch_encoders.py)和 [NLI](../experiments/dynamics/fetch_nli.py)。若硬件或 ONNX 版本不同，先复核开发组浮点面板与离散决策。正式分数不能回流调参。

~~~powershell
python -I -B -S experiments/action_shift/verdict.py
python -I -B -S experiments/response_audit/audit.py --summary results/r27-holdout/maps/summary.json
python -B -m unittest discover -s experiments/action_shift
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
foreach ($m in 'mini','deberta') {
  python -s -B experiments/dynamics/event_panels.py --data $data --encoders $enc --out "$run/$m" --split holdout --release-holdout --threads 1 --model $m
  python -s -B experiments/dynamics/event_score.py --data $data --run "$run/$m" --out "$run/r10-$m" --freeze "results/r10-$m-dev/calibration.json" --release-holdout
}
python -I -B experiments/action_shift/features.py --data $data --encoders $enc --out "$run/features" --models bge e5 mini rerank --split holdout --release-holdout
python -I -B experiments/action_shift/evaluate.py --data $data --panels "$run/features" --out "$run/r27" --split holdout --release-holdout --freeze results/r27-dev/frozen.json --sha256 869b256bb3b83b70190b410ae9cfb0b7de11b86dc8f491d5c78a596cd209b099
python -I -B experiments/action_shift/score_maps.py --data $data --panels "$run/features" --out "$run/maps" --release-holdout --freeze results/r27-dev/maps/calibration.json --sha256 45557a723a84d6af34b7778bc8ac7f2a615df4484205a2e5393f22791907151e
~~~
