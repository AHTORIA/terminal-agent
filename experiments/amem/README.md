# A-MEM 本地证据对照

实验编号 `AMEM-LOC-2-v1`。先读 [研究记录](../../research/AMEM.md) 和 [冻结协议](contract.json)。相同候选、问题和编码器下，比较论文仓库的原生记忆演化与普通向量、BM25、RRF。只评来源排名，不生成最终答案。

## 在本机复查

如果只想核对[已归档的检索结果](../../results/amem/q25b/scores.json)，无需运行模型或取得本地生成缓存。准备同一版本的公开 `locomo10.json` 后，从工作区根目录执行以下命令。第一条用 Python 标准库核对逐题证据、前十个来源、变长预算、配对胜平负和请求用量。第二条用项目计分器复算完整指标。两条命令均只读。

```powershell
$Python = 'work/phase2/env/Scripts/python.exe'
$Data = 'work/phase2/public/locomo10.json'
$Base = 'outputs/echo-evidence/experiments/amem'
$Results = 'outputs/echo-evidence/results/amem/q25b'
& $Python -I -B "$Base/tests/verify_release.py" --data $Data --run $Results
& $Python -I -B "$Base/score.py" --data $Data --out $Results
```

## 准备完整运行环境

以下路径从同时包含 `outputs` 与 `work` 的工作区根目录起算。运行端在进程内设置线程上限、禁用遥测，并只接受固定摘要的代码、数据、GGUF 和服务器。准备阶段已放好原始公开文件，脚本不会联网补齐缺失项。重新建环境时按协议的 `upstream` 取两个仓库的固定提交，只需其中列明的相对路径和许可证。用 Git blob 原始字节保存，避免工作树换行转换。论文仓库放入 `$Sources/paper`，工程仓库放入 `$Sources/official`。

```powershell
$Python = 'work/phase2/env/Scripts/python.exe'
$Sources = 'work/phase2/amem'
$Base = 'outputs/echo-evidence/experiments/amem'
$Data = 'work/phase2/public/locomo10.json'
$Encoders = 'work/phase2/encoders'
$Run = 'work/phase2/amem/q25b'
$Inputs = @('--sources', $Sources, '--data', $Data, '--encoders', $Encoders)
& $Python -I -B "$Base/run.py" @Inputs --work "$Sources/preflight" --check
& $Python -I -B "$Base/selfcheck.py" --sources $Sources --encoders $Encoders --work "$Sources/synthetic"
& $Python -I -B "$Base/tests/stress_fixture.py"
```

`--check` 只核对输入，另外传 `--server` 和 `--model` 时会检查模型与可执行文件的字节。合成检查只在 CPU 上用本地 ONNX 编码器和内存模拟的 JSON 响应。测试会穿过一次官方整合阈值，检查邻居索引、截断、回放一致性和错误退出。最后一条命令从上述工作区根目录启动，在固定的 `work/phase2/amem/dry-stress` 子目录执行与正式规模相同的模拟中断、恢复和重放。合成输出不参与正式分数。

## 正式运行

仅在已分配 GPU 的时段使用 `--live`。将 `$Server` 和 `$Model` 分别设置为已核验的本地 llama-server.exe 和 Qwen2.5-1.5B-Instruct Q4_K_M GGUF。相同目录只允许一个执行者，新的试验应换工作目录。首轮 `q25` 在 Windows 启动器处报错，未产生任何模型响应。修订启动路径后以 `q25b` 开始新计量。

```powershell
& $Python -I -B "$Base/run.py" @Inputs --work $Run --server $Server --model $Model --live
```

启动后查看 `$Run/progress.json`。计划 1,880 次请求。每次启动最多 7,200 秒后停止发送新请求，等待已发出的请求收尾。退出码 75 表示主动暂停。失败类型、调用序号和栈位置在 `$Run/attempts/`。核对原因后，用下面第一条命令恢复。恢复会按原顺序重算前缀，验证缓存的模型输入和响应摘要。若方法、数据、源码、依赖、提示或请求顺序变化，程序会停止。中断发生在服务完成响应和缓存落盘之间时，该次未确认的请求可能重发，不能据缓存条数断言底层只执行过一次。

```powershell
& $Python -I -B "$Base/run.py" @Inputs --work $Run --server $Server --model $Model --live --resume
```

完成后运行下面两条命令。前者只用保存的来源序号和官方证据字段重算统计。后者完全不启动生成模型，逐步复用本地响应，并对照每一份排名与测量文件。

```powershell
& $Python -I -B "$Base/score.py" --data $Data --out $Run
& $Python -I -B "$Base/run.py" @Inputs --work $Run --replay
```

`complete.json` 出现前不计算部分数据的结论。完整运行的详细用时、CPU 进程峰值及退出状态应以最后的 `attempts/*.json` 为准，`complete.json` 提供生成物摘要。原始公开对话、生成文本、缓存和临时服务目录仅在本机工作区，尤其不要共享或提交 `calls/`。另存的来源位置以每段完整对话为单位，从 0 开始。检索得分用 `scores.json`，逐题得失用 `outcomes.json`，预算和退化信号见 `measurements.json` 与 `meter.json`。

模型选择、第二个模型、更多对话或改换评测口径均需独立编号、更新冻结协议和校验摘要，并保留本轮结果。不要对已有前两段全量结果调参后继续称其为初次独立验证。
