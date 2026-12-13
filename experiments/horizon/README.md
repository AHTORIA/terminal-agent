# HorizonBench 复现与复核

该目录实现 R11 受限历史实验。结论与假设边界见[中文报告](../../research/R11.md)，开发组四份聚合见 [results/r11](../../results/r11)。原始假设、发现长度现象后的补充检查和时间负对照分别见 [PROTOCOL.md](PROTOCOL.md)、[LENGTH.md](LENGTH.md)、[TIME.md](TIME.md)。作者保留全部聊天上下文的整套模型评测与本实验不同。

## 数据、环境和权限

在仓库根目录运行，路径以 Windows PowerShell 示范。$w 设为仓库外可写目录。当前工作区已有依赖、公开数据和开发缓存，可直接执行下一节。冷复现可以任选一个新目录，磁盘需留出原始分片约 1.61 GB、筛选压缩文本及中间状态空间。整个流程不读真实用户档案。不要提交工作目录、原文、逐题提示、模型或预测。推荐 Python 3.12。实际版本为 3.12.10、NumPy 2.5.5、PyArrow 26.0.1、psutil 7.2.2、httpx 0.29.0、MSYS2 GCC 16.1.0。

```powershell
$w = [IO.Path]::GetFullPath((Join-Path (Get-Location) '..\..\work\phase2'))
$py = Join-Path $w 'env\Scripts\python.exe'
$data = Join-Path $w 'public\dynamics'
$work = Join-Path $w 'horizon'
$h = 'experiments/horizon'
$env:PYTHONUTF8 = '1'
```

仅在首次搭建时执行下面的环境准备。默认低内存读取还要求 PATH 中已有可信 GCC 或 Clang。若无编译器，可按下节改用标准 Arrow。自动化环境如已有解释器，可直接令 $py 为其绝对路径。

```powershell
py -3.12 -m venv "$w/env"
& $py -m pip install numpy==2.5.5 pyarrow==26.0.1 psutil==7.2.2 httpx==0.29.0
```

只有以下两条下载命令访问公开网站。第一条锁定 [CC BY 4.0 数据](https://huggingface.co/datasets/stellalisy/HorizonBench/tree/50941f00f90c03a5a60219d76393869b757b835a)，第二条仅下载并核对[作者 evaluate.py](https://github.com/stellalisy/HorizonBench/blob/4b5076b147c952499b7921f20f811dd5aca7ef0b/evaluate.py)。数据为 Shuyue Stella Li 等发布的合成历史。固定摘要见 [pins.json](../dynamics/pins.json) 与 [protocol.json](../dynamics/protocol.json)。只取 benchmark 及 sample，sample 仅比对十个重叠 ID。未访问心理状态图或纵向参与者调查。官方代码通过 [upstream.py](../dynamics/upstream.py) 的固定 AST 白名单读取四个离线函数，不运行其命令入口、模型调用或下载逻辑。

```powershell
& $py -B experiments/dynamics/fetch.py --data $data --sets horizon sample --download
& $py -B -c "from pathlib import Path; import sys; sys.path.insert(0,'experiments/dynamics'); from upstream import verified; print(len(verified(Path(sys.argv[1]),'horizon/evaluate.py',download=True)))" $data
```

## 脱机检查与一次性运行

```powershell
& $py -B "$h/test_horizon.py"
& $py -B "$h/run.py" --data $data --work $work --check
& $py -B "$h/run.py" --data $data --work $work --actions
& $py -B "$h/run.py" --data $data --work $work --trial
```

- 第一条只使用合成测试和内存中的 HTTP 模拟，不开服务。无 C 编译器时跳过可选的流式解码对照。第二条检查 [冻结摘要](frozen.json)、本地作者源码、六个分片和 sample 的字节数与 SHA、按人划分、已有开发预测的摘要。不会读取逐题答案或打开检验组正文。
- 第三条默认从已认证的 Parquet 分片低内存提取，顺序运行 source、projection、plan、shift、score、shortcut 和已冻结 shift 的独立计分。入口进程之间只通过私有目录交换内容。开发结果必须逐字节复现四份聚合。已有输出只允许相同内容，异常不会覆盖。通过每人的缓存隔离和每题内容校验降低串扰风险。中断后用相同命令续跑。为排除缓存影响，可指定新的 --work 和 --results，例如同时用 "$w/horizon-replay" 和 "$w/horizon-replay/metrics"。--results 只接收聚合，不含选项或用户键。
- 第四条只渲染并检查 86 个人各一题、四种条件的 344 条提示。预期摘要 a0a63c27a6e2c7cc098b042f2db0822af1e76f504ad262f9027f81aad3383aaa。检查完成即退出，绝不连接服务。该步骤和真实读者均不属于 CPU 主结果。
- 低内存路径先用 PyArrow 读取分层字段、展示选项和页面元数据。历史列的大字典按 [Parquet 编码](https://parquet.apache.org/docs/file-format/data-pages/encodings/) 验证页边界、定义层、位宽、字典索引和行数，再由本地编译的 [stream_snappy.c](stream_snappy.c) 按 [Snappy 格式](https://github.com/google/snappy/blob/main/format_description.txt) 顺序解码。只支持固定 SHA、单行组和实测字典结构。超出 64 KiB 回溯或 8 MiB 单条上限会失败。只把白名单行传给 Python，其他行只短暂经过解压滑窗。物理上共享页面与标签列仍需解压，不宣称检验数据在磁盘或内存中加密隔离。标签只对允许行取标量，用于评分。脚本级门禁用于防误用，无法防止有磁盘访问权的人主动绕过。
- 如希望使用原生解码，给 --actions 命令追加 --arrow，使用新的 --work。Arrow 即使 batch_size=1 也要解压完整字典，分片 0/1 要求采样时至少 2,250 MiB 可用内存，其他分片至少 1,650 MiB。原生复核一个已提取分片可用下面的命令，它比较二进制和选项，遇到任何差别就终止。低内存模式每分片要有约 330 MiB 可用空间，Windows 峰值以脚本记录的进程为准。

```powershell
& $py -B "$h/source.py" --data $data --work $work --worker 4
```

## 私有读者探针

需另备可信的本地 llama.cpp server 和 GGUF，即 $server、$model 两个已有文件。这里的命令说明如何调度，CPU 报告中没有模型推理。不要将同一个文件用于多个模型。由运行负责人选择一个空闲时段，再显式运行第一条。第二条只计分，不启动模型。

```powershell
$observed = Join-Path $work 'dev\q4.jsonl'
& $py -B "$h/local_reader.py" --data $data --work $work --run-local --server $server --model $model --out $observed
& $py -B "$h/run.py" --data $data --work $work --reader $observed --tag q4
```

- [local_endpoint.py](../local_endpoint.py) 启动专用子进程，禁用代理和外部回退，仅向 127.0.0.1 的回环端口发送请求。解码温度 0、种子 1729、上下文 12,288、最多 8 个生成 token、只允许展示的字母，关闭思考模式。按固定散列顺序逐条调用。遵循作者的单用户消息和末尾选择题格式。上下文只含可用日期，内容、角色截断和六日预算见原协议。四种条件使用原始候选顺序。真实输入 token 数要读服务返回值，不能把字符数直接当成 token 数。超长或解析失败均计入题目分母。
- 输出只存摘要、字母、可选的单字母概率和 HTTP 统计。头部含模型及服务二进制的 SHA-256、预测和请求摘要、生成设置、读者及端点源码摘要。服务未返回全部字母 logprobs 时仍使用作者解析器取得的首选字母，不用其余候选重排。已记录失败不会重试，三次连续传输错误会暂停。相同命令检查已完成的请求顺序、配置及摘要后续跑。截断行或不匹配立即失败，不自动修改原记录。
- 计分入口只接受完整的 344 个尝试，生成结果文件 dev-reader-q4.json 和 dev-reader-q4-length.json。没有任何逐题原文或标识。模型探针样本与全量开发人数相同、题数不同，不能与 1,061 题相减。必须看同一人同一题中有无历史的配对差，以及仅候选长度与位置的对照。

## 检验组访问

冻结后已经检验。原驱动在唯一的无可用历史位置发现动作路径未答而纯选项路径答对，主动中止。complete.py 保持所有冻结文件及各自分母，逐题核对差异是否都且仅由明确的 no_history 造成。它复用原驱动各个独立阶段。在已经完成 score.py 的工作目录可以追加 --resume。不得改超参数再把同一组称为独立验证。若仅需核对开发和冻结状态，请用上面的 --check。此处的命令不启动模型。

```powershell
& $py -B "$h/complete.py" --data $data --work $work --split holdout --release-holdout
```

## 独立复核清单

- 主表分割采用 [dynamics/SPLIT.md](../dynamics/SPLIT.md)。正式表的唯一 user_id 与论文生成总人口有区别。开发 86 人、1,061 题。余下 260 人、3,184 题的数量与成员摘要只来自元数据。原始文件中多次出现的同一人全部归在同一层；本目录不跨用户取回话语，也不把同人的其他题作为输入。
- 主策略先锁定 1,061 条动作和 86 条私有读者输入再计分。shortcut.py 另用批式元数据、独立选项长度实现和独立标签游标复核。shift.py 用独立分组计算恢复真实排序，再检查每一题与原实现一致。每个人物的成组重抽保留多题相关性，三种生成器固定为层，未把数万次位移当成新观察。
- [frozen.json](frozen.json) 摘要按 UTF-8 源码统一为 LF 计算，聚合按紧凑、键排序、末尾 LF 的 JSON 计算。锁定包括共享作者适配器、端点、全部程序与三份假设记录。文档说明不会进入模型。当平台、依赖或浮点库变化导致不一致，应先比对 projection、forecasts 和统计摘要，保留差异并报告，不能重写冻结文件来让检查通过。
