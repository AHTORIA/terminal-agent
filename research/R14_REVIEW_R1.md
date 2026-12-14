# R14P-3-R1　统一评分后的独立判定与历史成本复核

2026-12-14。本文提供复核入口，验收只用公开程序和临时合成材料。没有访问正式的研究目录、人物归档、预测、标签、日志或结果。**原运行未完整完成。即使 R1 通过统一验收，原第 11 组仍有一个未结清的窗口，研究总成本无法精确给出。**

[重建登记](PRE_RELEASE_R14_REBUILD.md)固定了 235 个沿用条件与 47 个新生成条件。[复核脚本](../experiments/procedure_rebuild/review.py)在原登记、[重建程序](../experiments/procedure_rebuild/rebuild.py)及[原独立复核器](../experiments/procedure_referee/verify.py)之外单独运行，不修改冻结代码，不发出网络请求或启动模型。它只接受完成统一评分后的证据，不能用来先查旧预测或部分组的成绩。

## 复核流程

1. 要求明确提供 `--released` 和此前留存的各阶段 SHA-256。先查评分中的标记是否消失，再核对独占开始标记、唯一完成回执绑定的计划、核验文件与总报告摘要。随后才读报告字节。中断、缺失或摘要不合均停止。
2. 核对原启动器清单、原日志及检查点摘要，确认旧第 11 组中断位置与未开跑的旧第 12 组。按已登记的命令矩阵逐参数比对新第 11、12 组，唯一允许改变的是输出目录。重建程序复查前十组副本和两组新作业的开始、退出、日志摘要及全套文件指纹。没有原第 11 组退出凭证时明确标记缺失。仍须查看此前独立记录的进程停止证据。
3. 仅将数据根指向旧研究根的 `data`，将 `runs` 和 `logs` 指向新研究根。[原复核器](R14_REFEREE.md)核对全套 12 组、282 个条件的账本与导出后，独立读取原裁决，核对同题双序交集、逐人比较及 P1–P6 每条不等式。保留单次整套启动时间线未核实的标志，另列两批次的实际回执。旧第 11 组的选择不参与判定。
4. 若给定[预登记判定程序](../experiments/procedure_audit2/confirm/decision.py)的摘要文件与先前留存的哈希，另比对四组中每个方法每人的 PSA、PET 双序交集、并列最强官方方法、P1–P6 全部子句和跨模型联合判定。未给摘要时 `decision_summary_matched` 为 `null`，独立判定照常运行。

## 历史支出

[旧第 11 组](R14_INTERRUPTION_AUDIT.md)按物理文件路径去重。核对同配置、99 个抽取位置、前 31 臂的更新窗口与 2,046 个逻辑读者槽位、共享读者引用、每个已结束窗口的上限和 HTTP 计量、失败及逐臂用量合计。用经核实的新同配置作业核对原始编辑器的确定性窗口结束位置，不将新费用或输出代入旧账。Gradient7 在 042 之前已落盘的每个窗口照实计入。旧条件不另行打分。

| 输出字段 | 含义 |
| --- | --- |
| `independent_review.conclusions` | 新矩阵的逐项条件、判定、按人计数和小样本敏感性。 |
| `spending.matrix_physical` | 重建矩阵按各作业唯一物理传输文件累计，前十组只计一次。 |
| `spending.abandoned.known_physical` | 旧第 11 组有凭证的物理请求与已知用量。按阶段另列缺输入、缺输出、缺计时的条数。 |
| `spending.known_physical_subtotal` | 以上两项逐字段相加。无完整用量的已知请求仍算一次，token 和延迟只合计有记录部分。 |
| `spending.unresolved` | 042 标记只有输入摘要，请求次数、输入、输出、延迟均为 `null`。未混入已知请求中的 `unknown_usage`。 |
| `spending.exact_research_cost` | 始终为 `null`。不能由新矩阵回推旧中断窗口消耗。 |

若旧 Gradient7 之前有凭证的编辑 HTTP 为 $A$ 次，原 cap 正常生效时该未结清窗口的尝试次数上界为 $99-A$。上界单列，不能当作实际次数。计量不覆盖供电、硬件占用或服务器未返回的用量。已登记的旧目录摘要只能约束其冻结后的字节。复核不能证明不存在未记录的请求，不能确认旧进程的实际停止时刻，也不重放官方优化器内部调用。

如来源、签收或新矩阵校验失败，程序停止，不给出通过的复核结论。若来源一致且新矩阵验证通过，旧账内部有缺件、重复归算风险或聚合不符，则保留新矩阵核查结果，输出 `spending.abandoned.verified=false`、旧组小计与历史已知合计均为 `null`，退出码为 2。退出码为 0 仅说明在既定范围内核对成功，仍存在未知窗口。

## 仅限统一评分已成功后的命令

从仓库根目录用原 Python 3.12。以下变量沿用[分阶段命令](PRE_RELEASE_R14_REBUILD.md)。`$old`、`$new`、`$commands` 分别为原根、新根、原命令矩阵。摘要取自各阶段独立保存的回执。核验文件在新根下。将新输出放在研究目录内、检查点和日志目录之外。首次写入只接受新文件。

~~~powershell
$reviewer = 'experiments/procedure_rebuild/review.py'
$review = Join-Path $new 'independent-r1.json'
$inputs = @('--released', '--study', $old, '--new-study', $new, '--commands', $commands,
            '--source-sha256', $sourceSHA, '--manifest-sha256', $manifestSHA,
            '--finish-sha256', $finishSHA, '--proof', $proof, '--proof-sha256', $proofSHA,
            '--report', $all, '--report-sha256', $allSHA)
$comparison = @('--summary', $summary, '--summary-sha256', $summarySHA)
& $py -I -B -S -X utf8 $reviewer @inputs @comparison --out $review
if ($LASTEXITCODE -ne 0) { throw 'Review receipts or incomplete historical costs' }
& $py -I -B -S -X utf8 $reviewer @inputs @comparison --match $review
if ($LASTEXITCODE -ne 0) { throw 'Review mismatch or incomplete historical costs' }
~~~

若尚未生成 `decision.py` 的摘要，设 `$comparison = @()`。第二条命令只重新核对同一批已完成的证据并逐字节比较复核文件，不调用统一评分。独立复核和正式评分回执应分开保留。

## 离线验收

~~~powershell
& $py -I -B -S -X utf8 'experiments/procedure_rebuild/test_review.py' -v
& $py -I -B -S -X utf8 'experiments/procedure_referee/test_referee.py' -v
~~~

[新增 8 项测试](../experiments/procedure_rebuild/test_review.py)和原复核器 13 项测试使用虚构样本。全矩阵测试将归档查询替换为虚构菜单和截点，原核查函数逐组验证 282 个合成条件。另以两阶段模拟启动、独占标记及回执验证跨目录衔接。旧账样例使 31 臂共享 66 个物理读者文件，另含 10 条中断前的 Gradient7 请求、无用量回包、未发送槽位与缺测延迟。负例包括未完成评分、错误输入摘要、空缺或多余旧凭证、预算与聚合错误、单条判定或个人交集被修改。没有启动正式任务。
