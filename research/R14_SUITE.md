# R14P　整组注册、成本核对与统一评分

[协调脚本](../experiments/procedure_suite/suite.py) 对接 `3c28797ec573e5824ae51e4840d861b893512f05` 的[公开回放入口](../experiments/procedure_replay/README.md)。它把计划中的每个人物、模型、预算、种子、方法和读者顺序纳入同一次验收。一个组漏做，或者只剩某种读者顺序，整套均不能进入评分。协调脚本不会启动模型。开发回归用了人工构造的文件和 `user_a` 可见特征，测试中计分端只返回合成计数。未打开保留人物、未读取基准答案，未获得任何研究分数。

## 注册和分批运行

在仓库根目录用[锁定解释器](../experiments/procedure/README.md)。以下是以公开开发人物示范的操作模板，`$server` 和 `$weight` 由操作者指定本地文件。实际研究另行固定人物、预算及方法，勿将示例当作预注册结果。`$runs` 专门存放本套回放目录，日志、注册文件、核验记录和汇总留在 `$runs` 及数据目录之外。原始文件留在仓库外。

~~~powershell
$w = '../../work/phase2'
$lm = "$w/lm-lock/Scripts/python.exe"
$coordinator = 'experiments/procedure_suite/suite.py'
$data = "$w/proc-public"
$dir = "$w/r14-suite-example"
$runs = "$dir/runs"
$plan = "$dir/plan.json"
$proof = "$dir/check.json"
$bins = @('--model', "q4=$weight", '--server', $server)
& $lm -I -B -X utf8 $coordinator freeze --plan $plan @bins --actors user_a --seeds 1729 --orders forward reverse --output 512 --profile 'q4:cap:none,fewshot,facts,plain7,last,signal_*' --profile 'q4:native:prompt_memory7,gradient7,metaprompt7'
~~~

`freeze` 只读取软件和二进制指纹。每个模型标识对应一个权重文件，不同标识不能重复登记同一份权重。添加模型时重复 `--model 标识=文件` 及 `--profile '标识:预算:方法列表'`。一个模型可以有一组 `cap` 和一组 `native`，方法集可不同。尾随 `*` 在注册时按已知方法展开，拒绝没有匹配项或重复覆盖。抽取随方法依赖自动执行。人物、种子和菜单顺序在各方案间一致。探针仍按上游前缀长度和固定时序回放。

记录命令返回的注册文件 SHA-256，连同方案存入独立、有版本记录的位置。后续传入先前记录的值，随输入文件现场重算无法发现该文件已被替换。计划中保留原入口需要的 `allowed` 和 `arms`，另列人物与各自数据指纹、逐模型预算下的方法、推理服务、权重、上游版本、运行环境、回放源码和协调端校验文件。命令生成时重新核对二进制。新机器做成本核验和计分只需匹配的代码、依赖、协议及数据，按已冻结摘要核对运行记录中的模型和服务。

~~~powershell
$planSHA = '<先前登记的计划文件 SHA-256>'
$study = @('--plan', $plan, '--sha256', $planSHA, '--root', $data, '--runs', $runs)
& $lm -I -B -X utf8 $coordinator commands @study @bins
& $lm -I -B -X utf8 $coordinator commands @study @bins --jobs 1 --select 'signal_*' --resume
~~~

第一条按人物、方案、种子的注册顺序逐个打印带编号的 PowerShell 命令，核对后由操作者依次执行。第二条仅示范有意分批时怎样继续指定组的方法子集，编号从 1 开始。目录名形如 `user_a--q4--cap--s1729`。更换菜单顺序、种子、配置、源码或方法清单后，应使用独立方案和目录。已授权涉及保留人物时，`commands` 和 `check` 均需另给 `--allow-reserved`，生成器只对相应人物附上原预测程序所需的 `--release`。这一步不会读取答案。

## 先验收，后评分

~~~powershell
& $lm -I -B -X utf8 $coordinator check @study --proof $proof
~~~

1. 核对全部目录与预测表齐备。额外组、孤立请求、未知文件、目录链接以及 `.pending`、`.interrupted`、`.writing` 都会中止验收。读取每个人物时只准加载特征成员，封住 `_answer_index` 和真正的 `mp.score`。以同一观察投影重算归档、探针、会话和消息统计。
2. 对照完整运行配置、实际传输、所有失败记录和读者顺序。原评分器在此阶段使用仅提供可见输入和空评分的代理，复核合法前缀、更新调度、读者请求及官方第一条消息。校验前后对每个文件取摘要。`check` 输出只有身份键、成本、状态计数和指纹，不含逐题选择、材料正文或分数。
3. 独立核读 `check` 文件，保存命令给出的核验文件 SHA-256。确认全组均在原方案内并获得统一揭盲授权后，才执行下方命令。`release` 没有选方法或选人物的开关。它重跑整个无标签核验，逐字节核对冻结文件并比对完整检查点指纹。通过后才在同一进程依次调用原 `score.py --release` 的 `main()`。

~~~powershell
$proofSHA = '<先前登记的核验文件 SHA-256>'
& $lm -I -B -X utf8 $coordinator release @study --proof $proof --proof-sha256 $proofSHA --release --out "$dir/all.json"
~~~

逐组结果先写临时目录，协调端抑制逐组控制台输出。全部计分、复核分母和文件指纹通过后才写出单个 `all.json`，`reports` 按作业目录名保留原评分结果。若评分中断，`check.json.pending` 标记会保留，即使改汇总文件名也不能直接重试。应保留现场，登记已进入评分阶段的事实并检查异常，不能再宣称这套结果全程未揭盲。进程被强制终止也可能留下临时文件。

## 成本和失败口径

| 字段 | 可解释含义 |
| --- | --- |
| `logical` | 将每种方法单独运行时应记的抽取、编辑和全部阅读都计入。共享调用在各自方法中重复出现。 |
| `physical` | 按同一作业内唯一传输检查点计费。不同人物、模型、种子或预算目录的相同内容不跨目录去重。 |
| `amortized` | 一次实际调用由用到它的不同方法均分。同一方法若重复命中该缓存只参与一次分摊。核对各方法分摊总和与实际请求数、token 及耗时一致。 |
| `unknown_usage` | 缺少完整用量的请求数。所报 token 为已知部分。`slots_without_http` 另计没有发出传输的步骤，不能据此推算服务端算力。 |
| `failed_reads`、`failed_extractions`、`failed_edits` | 失败记入成本，按原协议处理。读者错误在对应题上保留空选择，更新失败沿用先前程序。 |

`cap` 每种方法的编辑请求不超过该人物可见会话数，`native` 保留原生调用次数，二者均统计内部反思、失败尝试及返回 token。抽取每段最多一次，读者每题每顺序最多一次。输出检查依据回传用量，未返回的 token 数量仍未知。`pre`、`pet`、`psa` 分母分别与 5、5、28 核对，`cs` 的有效配对数可因人物而异，同一人物跨方法和顺序必须一致。失败数必须与无效选择数一致。

## 复验与适用边界

~~~powershell
& $lm -I -B -X utf8 experiments/procedure_suite/test_suite.py --dev-root $data -v
~~~

[回归](../experiments/procedure_suite/test_suite.py) 共 13 项通过。省略 `--dev-root` 时跳过一项公开特征检查。四组人工运行覆盖两条虚构轨迹、双预算和双菜单顺序，所有方法独立记账为 92 次，按模拟传输去重后为 38 次，其中 14 次没有完整用量。此处只验证程序。另用模拟传输检查官方 `prompt_memory` 首请求和修改后的摘要。开发人物 99 段及 33 道探针只走特征读取与模拟预测，未计基准分。用 PowerShell 原生解析器验证六条生成命令，包含空格和单引号路径，未执行它们。

原 `replay.py --freeze` 允许已登记方法的子集，`score.py` 独立执行时也只检查传入组。这里的方案约束依赖操作者固定外部摘要并使用这个统一入口，不能防止绕开协调脚本或手工另建注册方案。检查点记录不能证明未记录的请求从未发生，官方后续反思消息也没有逐条独立重放。详见[原入口审查](R14_REVIEW.md)。多种子取样共享同一人物历史，统计时不能把它们当作新增人物。
