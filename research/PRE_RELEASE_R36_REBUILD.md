# R36 R1 事前补充登记　请求发送前故障后的独立重建

登记版本为 `R36-selection-v1-R1`。本登记在旧运行已封存、尚未开分、新正式请求尚未开始时制定。保留[原登记](PRE_RELEASE_R36.md)及其全部失败记录。仅此一次，在新的公开登记和独立核对后收集完整 Q4 面板。两次运行分别报告，旧 Q4 保持未评分。结果必须标明有过故障、重建发生在同一批题上、两组来源提交不同。角色分离和文件摘要只能提供审计依据，不能证明任何人从未查看过数据。

## 固定旧收据

| 对象 | 值 |
|---|---|
| 原始公开提交 | `d8d8bec2fa062cb15433575dea0b70fb41e0a426` |
| [旧登记](../experiments/episode_design/registration.json)的规范 SHA-256 | `1161d020afaf2ea2e654e289e124c8a689bc48e0c03b37117930bb58c9a47a21` |
| 原始 proof.json 的规范 SHA-256 | `cfade4f9d02626cc15180dd079ddb85f0d5b6af3808e008620ca0c28b2cbb66d` |
| 原始题库锁 | `83ae182679158adb77cca9c31a421deee258a62aac375a626624e501c2ba55c5` |

旧 Q4 在 259 道题的第一次请求编码前全部发生 `UnboundLocalError`。原函数中接收响应的局部变量 `wire` 遮蔽同名编码函数。函数第一句读取尚未赋值的局部变量，在构造 HTTP 连接前失败。由固定代码、同一异常的完整记录和可复现的故障位置，判定正式模型请求为零。所有 12 种 Q4 方法在旧记录中仍各失败 259 次。旧 CPU 的 23 种方法全数保留，重放仅用保存的特征核对决策，不再执行编码器。不得挑题、改用新 CPU、从旧 Q4 补题或把这次故障解释为模型能力。

## 变更边界与盲核

需要两份相互独立的代码副本。环境变量 `ECHO_R36_ORIGINAL_TREE` 指向上表的原始公开提交。旧登记锁定整个 `core` 目录，产品开发后文件会变化。程序先核验旧副本的根路径、HEAD 和工作树，再从该处加载原始 `episode_design`、`core`、竞争方法、服务启动代码、题库接口和统计脚本，复算旧登记的全部摘要。R1 副本只提供新增修复、执行入口、测试、补充登记及其锁。两份副本不得相互嵌套。盲跑和开分的证据目录都放在两份代码副本之外。

[修复](../experiments/episode_rebuild/transport.py)继承原始 `Panel`，仅将 `ask` 内的响应变量及两处引用改名为 `reply_bytes`。程序逐字核对三处替换、继承关系和依赖，直接使用原始提示、请求字节生成、解析、失败处理、决策和[统计脚本](../experiments/episode_design/compare.py)。沿用原登记的样本、预算、指标、全部 30 次比较的 Holm 家族、门槛、三项联合判决和辅助报告。没有新增比较或事后筛选。新登记锁定修复、收据程序、测试和本文件，旧登记继续锁定原代码、环境、题库及资产。

每题按原顺序独立进行 single、direct、temporal、challenge 四读，预计 1,036 条请求记录。温度 0、种子 1729、上下文 12,288、单次生成至多 192 token、超时 240 秒，服务器 6 线程。不重试。原单提案与三提案预算分别报告。每次请求检查原始字节摘要、时间、状态、响应摘要、用量与失败标记。统计有记录的调用、收到完整响应的数量、HTTP 状态、无完整响应、响应无效、提案无效和合法提案。用量仅合计有合法非负计数的记录，另列计数分母。一次请求记录不能证明服务端完成了推理。连接、超时、HTTP、解码或提案错误按原规则留在分母中。缺失请求记录、整题无调用日志、面板中断、错配或重放不一致均阻止生成新证明和开分。留下全部证据，不能换目录再跑已开始的正式调用。

[执行入口](../experiments/episode_rebuild/study_r1.py)要求旧目录只有 `cpu`、`q4`、`predictions.json`、`proof.json`，无开分文件。旧目录只读。按旧锁检验两个面板的起止记录、四份文件摘要、逐题输入和输出、原始证明和所有异常。新 Q4 在另一仓库外空目录独立采集。重放新日志时按原题序逐项核对输入摘要，合并原 CPU 与新 Q4 共 35 种方法。新证明同时绑定旧证明、原失败面板回执、保留的 CPU、全新 Q4、请求统计及合并预测。开分前先独立公开新证明的规范 SHA-256，只允许新合并预测按原规则开分。程序在首次计分前独占写入 `opened.json`，若开分中断也不重新开启。后续 `check` 只重放并核对已完整保存的结果。程序验证本地提交和干净工作树，公开性、未曾开分和跨目录唯一性仍须由独立执行者核实。

## 执行顺序

从公开 R1 提交的干净副本运行命令，使用旧登记指定的 Python 环境。`$oldTree` 是原始公开提交的独立代码副本路径，`$old` 是旧运行的证据目录。`$server`、`$q4` 为原锁指定的本地文件，`$dev`、`$fresh` 是不同的仓库外空目录。每条命令必须成功才进入下一步。开发和正式运行均须配置同一旧代码路径。仅用于登记校验的默认 `pin` 可在新提交前核算摘要。预检、开发采集、正式采集、全部重放和开分均要求新旧两个 HEAD 不同且两份工作树干净。开发采集默认绑定新副本当前 HEAD，正式操作必须逐次传入公开 R1 提交。离线测试只模拟内存中的 HTTP 套接字，复用原生请求及响应解析。正式运行前先用完整 15 道开发题检查实际服务端、60 次请求记录和用量，不依据开发结果修改方法。

~~~powershell
$env:ECHO_R36_ORIGINAL_TREE = (Resolve-Path -LiteralPath $oldTree).Path
$script = "experiments/episode_rebuild/study_r1.py"
$bins = @("--server",$server,"--q4",$q4)
& $py -I -B -X utf8 experiments/episode_rebuild/tests.py
& $py -I -B -X utf8 $script pin
& $py -I -B -X utf8 $script capture --split dev --root $dev @bins
~~~

从公开收据独立取得 R1 提交 `$head` 与[新登记](../experiments/episode_rebuild/registration.json)的规范摘要 `$pin`。核对旧收据和上列四项，再执行正式盲跑。所有正式步骤都要求相同的干净 R1 提交，原 CPU 和失败 Q4 的记录头必须同为旧公开提交。

~~~powershell
$run = @("--split","test","--original",$old,"--root",$fresh,"--preregistered","--receipt",$head,"--pin",$pin)
& $py -I -B -X utf8 $script preflight @run @bins
& $py -I -B -X utf8 $script capture @run @bins
& $py -I -B -X utf8 $script verify @run
~~~

核对两面板及旧故障回执，再公开新 `proof.json` 的规范摘要。独立执行者从公开收据取得 `$proof`，使用同一干净提交和完整的两个证据目录。`attest` 在未开分状态下只读重放两份证明。单独执行下一条 `release` 时会再次核对全部记录。

~~~powershell
& $py -I -B -X utf8 $script attest @run --proof $proof
& $py -I -B -X utf8 $script release @run --proof $proof
& $py -I -B -X utf8 $script check @run --proof $proof
~~~
