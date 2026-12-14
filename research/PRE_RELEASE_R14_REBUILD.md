# R14P-3-R1　中断后分组重建登记

2026-12-14。此文件登记一次有条件的分组重建。**原 R14P-3 作业未完整完成，P1–P6 未判定。** 登记及准备清单的生效时间以重建执行前另存的外部版本回执为准。本文不构成已执行、已核验或已评分的证明。

## 保留与重建的边界

[原方案](PRE_RELEASE_R14.md)及[原注册表](../experiments/procedure_suite/registered.json)继续约束方法、人物、历史投影、预算、软件、权重、种子、顺序、失败处理、共同命中、统计和全部证伪阈值。原表字节 SHA-256 为 `301a60eaed5b28ca376ead892ec6645bfa2202c82a3c2bd6ec0b451c0736a655`。冻结协调器来自 `snapshot-edef8f9`。唯一改变是本次矩阵的来源及对应的启动记录。披露以下已知情况，并在执行前另核实此前是否曾经读取标签或按结果做选择。如发现此前已揭盲，停止本登记路线。

- 原第 1–10 组报告已结束。先检查逐组起止、成功退出、日志字节摘要与注册顺序。对原始目录建立包含子目录和每份文件 SHA-256 的清单。仅将这十组共 235 个条件按原字节独立复制到新的唯一工作目录，验证源与副本一致。未在原作业结束时另存的逐文件摘要，只能从本次清单冻结时起证明未变。不能凭此断言此前从未改变。
- 原第 11 组 `user_d--smp--cap--s1729` 在前 31 臂之后中断，留下 `gradient7/edits/042.pending`。原目录、原日志、所有已完成和未完成输出完整留存。无退出回执时明确保留空值，不能事后补造退出时刻。执行前还须独立核实原进程已停止。旧第 11 组的任何抽取、编辑、读者缓存与预测均不进入新矩阵。新根下从零生成其全部 35 臂，然后才首次运行第 12 组 `user_d--smp--native--s1729` 的 12 臂。
- 每个新作业都使用原协调器按原次序生成的完整命令，逐一核对与原命令的参数，仅替换 `--out`。沿用原 `study/data`，不复制或链接归档。模型、服务器、程序、包版本与计划须经冻结程序核对。预测程序里的 `--release` 仅允许读取保留人物的可见特征。重建启动器不调用评分程序。
- 先记录不完整原运行及本次选择，固定唯一来源快照、目标根、脚本、登记文本、命令和清单摘要。禁止按结果选择版本、调整方法、复制旧第 11 组中的某些臂、先给其他组判分、在第二个目录再试或从中断标记继续。若无法证明来源、顺序、成本账本完整，或执行再次中断，保留现场并停止本次重建。没有新登记不得继续使用这次不完整结果。

## 报告口径

新矩阵如通过验收，报告为**预设方法的分组重建**。三位人物、两种模型、两个预算、12 个作业、282 个条件，235 个沿用条件和 47 个新生成条件。P4 和 P5 涉及重新生成的第 11 组，不比较两版命中率。不能将此次工作称作原运行成功、整套独立复现或新人物验证。沿用[原六项合取条件和三人统计](R14_AUDIT2.md)。小样本与固定历史局限不变。

分析矩阵按[原套件](R14_SUITE.md)分别列出逻辑消耗、物理消耗、按使用方法均摊的消耗、失败、已知用量、未知用量和延迟。另列原第 11 组全部已知支出及未结清窗口。旧第 11 组中的 HTTP 请求次数、token 和延迟如无凭证保持未知，不能用本次重跑推算，也不能记成失败一次、费用为零或已用满上限。前 10 组仅复制，不重复计费。已知研究总支出小计等于重建矩阵的物理已知支出加旧第 11 组的物理已知支出。若原第 11 组已知支出尚未经独立核实，单列未核实并暂不公布该合计。中断解释和情形界见[独立审查](R14_INTERRUPTION_AUDIT.md)。

## 分阶段操作

从仓库根目录使用原环境。下列变量由操作者给定，`$old` 为原研究根，`$new` 为新的、尚不存在的仓库外同级目录，`$suite` 指向原 `snapshot-edef8f9/experiments/procedure_suite/suite.py`。解释器、原计划、原命令矩阵、两个权重及服务端均使用原绝对路径。各阶段单独执行。核对并独立留存上一步的摘要后，才填写下一步的摘要变量。所有清单、命令、日志和报告均留在仓库之外，仅发布必要的摘要和聚合信息。

~~~powershell
$launcher = 'experiments/procedure_rebuild/rebuild.py'
$planSHA = '301a60eaed5b28ca376ead892ec6645bfa2202c82a3c2bd6ec0b451c0736a655'
$base = @('--suite', $suite, '--plan', $plan, '--sha256', $planSHA,
          '--model', "q4=$q4", '--model', "smp=$smp", '--server', $server,
          '--study', $old, '--new-study', $new, '--commands', $commands, '--allow-reserved')
& $py -I -B -X utf8 $launcher @base --inventory
if ($LASTEXITCODE -ne 0) { throw 'Inventory failed' }
~~~

`--inventory` 不写研究目录。它只解析启动器元数据、注册方案、命令和标记格式。旧日志和检查点按不透明字节取摘要，不解析对话、预测或标签。记录输出的 `source_sha256` 为 `$sourceSHA`。核对原第 11 组中断情况与原第 12 组未起跑。先确认新研究根和复核程序版本。

~~~powershell
$origin = @('--source-sha256', $sourceSHA)
& $py -I -B -X utf8 $launcher @base @origin --prepare
if ($LASTEXITCODE -ne 0) { throw 'Preparation failed' }
~~~

`--prepare` 独占创建目录并复制十组，产出 `rebuild.commands.txt` 和 `rebuild.prepare.json`。核对清单和两个新命令，外部登记清单摘要 `$manifestSHA`、新旧研究根标识、登记文本及启动器版本、原中断和未揭盲状态。保留回执后才运行下一步。

~~~powershell
$prepared = @('--manifest-sha256', $manifestSHA)
& $py -I -B -X utf8 $launcher @base @origin @prepared --execute
if ($LASTEXITCODE -ne 0) { throw 'Stop and retain interrupted reconstruction' }
~~~

`--execute` 仅启动第 11、12 组。新 `logs/rebuild.started` 和逐组 `.started`、`.log`、`.exit` 记录独立两组的顺序。没有合成旧启动器的整套完成记录。完整检查后输出 `rebuild.finished.json` 摘要 `$finishSHA`。核实独立时间记录，单独运行验证及原无标签预检。

~~~powershell
$finished = @('--finish-sha256', $finishSHA)
& $py -I -B -X utf8 $launcher @base @origin @prepared @finished --verify
if ($LASTEXITCODE -ne 0) { throw 'Reconstruction verification failed' }
$proof = Join-Path $new 'check.json'
$study = @('--plan', $plan, '--sha256', $planSHA, '--root', (Join-Path $old 'data'),
           '--runs', (Join-Path $new 'runs'))
& $py -I -B -X utf8 $suite check @study --proof $proof --allow-reserved
if ($LASTEXITCODE -ne 0) { throw 'Whole-matrix preflight failed' }
~~~

核对并独立留存 `check` 输出的 `$proofSHA`。在下列步骤中将整套作业的逐文件摘要与重建回执绑定，并由独立程序复核无标签成本。

~~~powershell
$ledger = @('--proof', $proof, '--proof-sha256', $proofSHA)
& $py -I -B -X utf8 $launcher @base @origin @prepared @finished --verify @ledger
if ($LASTEXITCODE -ne 0) { throw 'Proof does not match this reconstruction' }
& $py -I -B -S -X utf8 'experiments/procedure_audit2/confirm/proof.py' @ledger
if ($LASTEXITCODE -ne 0) { throw 'Independent cost review failed' }
~~~

只有全部通过、登记首次核验摘要并确认统一揭盲授权后，才由负责人按[原整套入口](R14_SUITE.md)在新根中执行唯一一次统一评分。保留原数据根和新运行根、首次 `.started`、`.released.json`、总报告摘要和独立时间记录。评分一旦中断不得自行重试。原[独立复核器](R14_REFEREE.md)默认单一研究根，跨根核查须显式指定旧数据根和新运行根，并使用以上两段启动凭证。不能把旧启动器时间线标作已完整核验。

## 离线复验

[启动器](../experiments/procedure_rebuild/rebuild.py)和[合成测试](../experiments/procedure_rebuild/test_rebuild.py)可独立复核。测试只读取公开注册、程序和自建临时文件。用模拟调用替代模型，不触碰正式现场。

~~~powershell
& $py -I -B -S -X utf8 'experiments/procedure_rebuild/test_rebuild.py' -v
~~~
