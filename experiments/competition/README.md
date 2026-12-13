# R09　复现和正式运行

[中文研究报告](../../research/R09.md) · [主协议](PROTOCOL.md) · [日期遮蔽](DELETION.md) · [日期重排](RERANK.md) · [问题措辞](STYLE.md) · [独立基线和敏感性](TRANSFER.md) · [版本锁](frozen.json)

所有命令从仓库根目录运行。使用 Python 3.12 和[项目实验依赖](../requirements.txt)。R09 不调用付费 API，不读真实用户数据，不调用 GPU。评分对象是 [ES-MemEval 公开合成部分](../esmemeval/README.md)，沿用作者及来源许可说明。R09 不接受真实聊天数据库作为输入。数据和模型缓存放在仓库外。

## 已有本地缓存

PowerShell 示例的前三行适用于本工作区。其他机器可以重新设置这些路径。所需原始数据与模型不在 Git 中。

~~~powershell
$w = '../../work/phase2'
$d = "$w/public/esmemeval"
$py = "$w/env/Scripts/python.exe"
$run = 'experiments/competition/run.py'
$dev = @('--data', $d, '--plan', "$d/esm-dev", '--r04', "$w/runs/r04-esm-dev", '--encoders', "$w/encoders")
& $py -B $run check @dev
& $py -B -m unittest discover -s experiments/competition -p 'test_*.py' -v
~~~

**只读预检**检查 23 份锁定的源码与协议、两种编码器版本、10 份开发回执、一手 ESM1 与 R04 开发缓存、BGE 文件。无下载、无推理、无任何测试路径。它不检查十二人目录是否存在，对包含解封参数的 check 命令会直接拒绝。冻结清单只能检查意外改动，不能替代第三方签名。

**复算现有开发预测的全部统计**使用下列命令。若签入的统计文件和重算字节不同，命令会退出，原文件保持不变。只需 ESM1 的开发投影和程序依赖，不需要 ONNX 权重或上游 R04 分数。

~~~powershell
& $py -B $run rescore --data $d --out results/r09
~~~

**开发全流程**会复用已准备好的 ESM1 与 R04 原始分数，重新编码、按人训练、运行四组补充实验和五条评分链。首次在新环境建议指定空输出目录。若要严格核对同机重放，可将下面的目录改为 results/r09，命令只验证已存在结果，不覆盖不同内容。

~~~powershell
& $py -B $run run @dev --out "$w/runs/r09-replay"
~~~

开发投影必须先用 [ESM1 数据入口](../esmemeval/README.md)建立。完整版本需要 ESM1 的原句级分数和 R04 的同日扩展池 logits。若只有本地数据与模型文件，按下列顺序生成新的开发上游缓存。R09 主体限制一线程，R04 和 ESM1 的下列参数保持原协议，分别属于独立上游步骤。无权访问原发布数据时，不能用其他版本混入。

~~~powershell
& $py -B experiments/esmemeval/esm_data.py --data $d
& $py -B experiments/esmemeval/esm_plan.py --data $d --encoders "$w/encoders" --out "$d/esm-dev"
& $py -B experiments/pair_panels.py --track esm-dev --data $d --scores "$d/esm-dev" --encoders "$w/encoders" --out "$w/runs/r04-esm-dev" --batch 16 --threads 3
~~~

首次需要联网取公开数据时，请按 ESM1 说明使用其下载参数，另以项目的 fetch_encoders.py 下载 bge-small-en-v1.5 和 ms-marco-MiniLM-L-6-v2。R09 代码本身只做离线校验。上游累计耗时、原始文件 SHA 与 ONNX 后端可能因新环境而异。新环境复算应比较逐题排序、差值与分母。严格 check 依赖本次固定的原始快照，不会把重建的另一批次误识别为登记的正式输入。

## 只用轻量日融合基线

不必生成 R04。用已锁定 ESM1 开发分数可以得到独立组合的匿名有序位置。该命令只产生预测，正式分数以完整审计为准。

~~~powershell
& $py -B experiments/competition/hybrid.py --data $d --plan "$d/esm-dev" --out "$w/runs/r09-hybrid.json"
~~~

接入时只需传当前问题、按时间排好的本人可见原话、每条话的自然日及对应的 BGE 问句内积。对于多个用户必须先在上游完成用户与权限隔离。该函数返回五个原始位置，不作权限判断、不主动写入、不解释用户心理。

~~~python
from experiments.competition.hybrid import rank
positions = rank(query, user_turns, iso_dates, query_to_turn_scores)
~~~

## 负责人冻结后的独立检验

下列步骤仅供已记录解封决定的负责人使用。先按 ESM1 的分组合同生成独立的 esm-holdout 计划，再按 R04 原协议生成 r04-esm-holdout 完整面板。R04 必须显式指定 `--batch 16 --threads 3`，默认批大小 24 与开发条件不同。不能给开发者试跑某一部分，也不要重新分割。控制端事先记录冻结清单摘要。独立组训练只用开发六人的二值标签，内层阈值只由他们确定。评测集本身未加密，命令行命名和检查属于工作流隔离。

~~~powershell
$panel = Get-Content -LiteralPath "$w/runs/r04-esm-holdout/complete.json" -Raw | ConvertFrom-Json
if ($panel.settings.batch -ne 16 -or $panel.settings.threads -ne 3) { throw 'Different R04 batch or thread setting' }
& $py -B $run run @dev --split holdout --release-holdout --test-plan "$d/esm-holdout" --test-r04 "$w/runs/r04-esm-holdout" --out results/r09/holdout
~~~

run.py 在开始完整独立检验前做同样的开发预检。按顺序写出主预测、逐日遮蔽、日期融合、措辞干预、独立轻量预测五份不可覆盖文件，然后才由 R09 的评分端首次读取独立组标注。每个预测或评分结果都包含上游摘要。若中断，再运行同一命令将从第一步重新校验并计算。若发现不匹配会中止，负责人需要先解释异常和记录重试原因。本程序不发送外部数据，也不会自动放宽判据。

核对独立组的十份文件时，最终的 holdout-audit.json 应包含所有九份父文件指纹，独立轻量结果的 exact_hybrid_reconstruction 应等于题数。每个报告分别保留原题型拒答、引文覆盖和按人物重抽结果。不能将独立组重新用来筛选开发策略或覆盖本报告的失败结论。
