# R20 公开情感评测复现

先读[研究报告](../../research/R20_AFFECT.md)。[开发前约定](PROTOCOL.md)、[追加诊断](FOLLOWUP.md)和[阈值诊断](CALIBRATION.md)分开记录。主结果为 [dev.json](dev.json)，事后阈值结果为 [risk.json](risk.json)。所有数据来自公开虚构情境、合成对话和人对这些材料的评分。没有导入用户聊天，也不需要在线推理。

## 历史结果与当前版本

最早的 [dev.json](dev.json) 和 [risk.json](risk.json) 保持原字节。[旧版树](https://github.com/AHTORIA/terminal-agent/tree/0c2884abf687e9ebdf757b3bab8671e1bf0bbaa1) 可直接复算原版指纹。R15 修复语句范围、转述和回复长度投影后，旧核验按预期报告源码指纹不符。先另存新版实测，逐项比较旧结果，只有 purpose、support、timeline 的源码摘要发生变化。随后为两份校验器注册 [scope_receipts.json](scope_receipts.json)，固定历史结果全文摘要和新代码清单，所有结果字段和数值容差维持原样。新版本 13 项测试、主结果和追加分析均重新核对通过。二次核验完整输出摘要分别为 8f07fa3d0d6886ed7b86251bbea2e69627e26930e6e9679b2e85754ea9d5b191 与 333a7ba0ffc214b233d8ddece1d4076843b072d870dcd39f7d525d9991be2fa1。这里没有测量新生成回复的质量。

## 一次复核

工作目录为仓库根目录。相对路径按本工作区的 `outputs/echo-evidence` 布局编写。缓存固定在仓库上两级的 `work/phase2/affect-public`。另行克隆时保留相同层级，例如 `project/outputs/repo`，以便把缓存留在 `project/work`。首次运行需要从公开数据站下载约 18 MB。此后断网即可复算。若已有环境，直接从第二段命令开始。

```powershell
py -3.12 -m venv ../../work/phase2/env
$python = "../../work/phase2/env/Scripts/python.exe"
& $python -m pip install -r experiments/affect_public/requirements.txt
```

```powershell
$python = "../../work/phase2/env/Scripts/python.exe"
$r = "experiments/affect_public"
& $python -B "$r/data.py" --fetch
& $python -B "$r/test_affect.py" -v
& $python -B "$r/run.py" --verify
& $python -B "$r/calibration.py" --verify
```

- 单独运行 `data.py` 只校验已存在的文件。下载地址、版本、字节数与 SHA-256 见 [pins.json](pins.json)。文件不符时立即报错，不会以新版本覆盖旧缓存，也不会执行上游代码。MentalHealthBench 只从固定 ZIP 成员流式读入，保留 system 背景并隔离 canary 和评分条目。
- `run.py --verify` 重算主结果并比较所有聚合字段及依赖源码摘要，浮点容差为 1e−7。无参数时打印聚合，`--save` 写到私有缓存，文件名带摘要。主数据的预留层没有评分开关。EMPATH 复算公开汇总，未拆分或训练。附加脚本 `calibration.py` 对训练组做四折外推，沿用原始训练与开发划分。
- `dev.json` 和 `risk.json` 只含计数、聚合统计和指纹。代码指纹将换行统一为 LF。验证通过表示这次运行符合固定来源、分组与分析。若之后更改聊天策略，源文件指纹也会变化，需保留旧结果，使用新的结果文件比较。
- 已测 Windows Python 3.12.10。其他系统采用同一层级的虚拟环境 Python。依赖见 [requirements.txt](requirements.txt)。所有主脚本以单线程 CPU 数值库运行。网络、下载和解释器启动时间未计入计算耗时。

## 不启动模型的请求闭环

```powershell
& $python -B "$r/local.py" --task ea --language zh
& $python -B "$r/local.py" --task ea --language zh --limit-groups 1 --id demo --mock
& $python -B "$r/local.py" --task ea --language zh --limit-groups 1 --id demo --score-mock
```

无执行参数时仅计算请求数和摘要。模拟模式使用 HTTPX MockTransport，在内存中返回固定字母 A 和模拟用量，不访问网络、不加载模型。模拟计分走完同一套指标代码后丢弃伪分数，只显示模拟标记、次数与校验状态。完整请求表如下。

| 任务 | 语言 | 开发组 | 每种顺序的请求 | 两种顺序总请求 | 请求表摘要前 12 位 |
|---|---|---:|---:|---:|---|
| ea | zh | 102 | 102 | 204 | ea4586be30ec |
| ea | en | 102 | 102 | 204 | 00a20df3712a |
| eu | zh | 66 | 204 | 408 | c0e8ae132988 |
| eu | en | 66 | 204 | 408 | ca9b085c430b |
| gdb | en | 28 | 1,742 | 3,484 | 74b88bc5f362 |

## 可选真实本地评估

以下为后续运行方式。本轮只验证上述模拟路径。准备本机已有的可信 llama.cpp 服务器和 GGUF 文件。只有 `--run-local` 会调用 [local_endpoint.py](../local_endpoint.py) 启动独立回环服务，可能使用显卡。没有远程地址选项、付费 API 或远程回退。不要将不可信可执行文件传给它。

```powershell
& $python -B "$r/local.py" --task ea --language zh --id qwen-a --run-local --server $server --model $gguf
& $python -B "$r/local.py" --task ea --language zh --id qwen-a --score-local
```

`$server` 与 `$gguf` 代表本机相应文件的绝对路径。EU 改用 `--task eu`。GDB 用 `--task gdb --language en`。如需少量运行，可在生成和计分的命令中同时加入 `--limit-groups 1`，它取开发组摘要排序前一整组。不同预算和不同模型应使用不同的 `--id`。禁止把小样本结果混作全开发集。

- 固定上下文 12,288，温度 0，种子 1729，禁用思考模板并用文法限制单字母，总上限 8 个输出 token。服务器、模型、源码、请求、每条提示均留 SHA-256。密钥、完整提示、自然语言回复、评分员与候选生成器身份均不写日志。
- 生成日志只在私有缓存，分开记录模拟和实模。每条先写开始，再写结束与 HTTP 计量。相同命令复跑会核对全部已完成记录。开始后未记结束的条目保留为中断失败，不重复发送。二进制或配置变化、日志截断或连续三次无效答案都会停下。单次失败保留分母。计分可见 input、output、ms 的实际观测数、合计和中位数，不用零填补缺失用量。
- EmoBench 分开问情绪和原因，不给参考答案。每题按文本摘要排序和逆序各问一次，映射回原选项。报告两序各自正确率、两次均正确的稳定正确率和同内容复选数。EU 必须两问都正确。原文四种选项排序、每种五次多数投票的设置与本设计不同，不能当作原榜单复现。
- GDB 每次只给一条用户输入与一个已发布的候选回复，交换类别顺序后再判一次。无效答案按分类错误计入，排序时风险为 0.5，二次平均风险用于综合排序。输出分母、双序一致与同题比较。该评分只用于复核已有回复的偏离标签，不给新生成回复继承旧人评。没有 MentalHealthBench 或 EMPATH 的生成入口。

新增脚本和内部分析遵循本仓库许可。外部材料的独立授权及归属见[报告的来源表](../../research/R20_AFFECT.md)。请勿把私有缓存、样题、对话截图或局部标签一起提交。
