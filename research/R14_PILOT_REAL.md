# 五组先导的首次本机模型记录

15:25 至 15:32。已读入并保留 [pilot 分支的四个文件](https://github.com/AHTORIA/terminal-agent/commit/1fd63cc2e9dbbe2c0bd8addebd240e23b2fdf583)，原生列表轨迹接口、三轮历史、五个方法及三个探针原样使用。运行取本地 6fc8411 的只读副本，对应 [GitHub 检查点](https://github.com/AHTORIA/terminal-agent/tree/5376e901687970a4c1d2f0c7ec8b78d0adb2a57b)。这次**模型推理是真实的，用户和情境是合成的**。调用 [LangMem 原生 factory](LANGMEM.md) 的正式源码，使用 llama.cpp 和温度 0 的两份本地量化模型。每个请求最多 512 输出 token。深度思考、原始请求、策略和回复正文不入结果库。只取独立临时数据库，不查用户资料。不启用远程模型。

## 可复核的计数

下表为每种方法在两个场景合计的“进入图 / 交付”探针数，**每格的原定分母是 6**。失败仍计入本来应完成的 6 次。前后两种场景共用前两条反应，只换第三条。每个实现每个场景只训练一次，每个探针单独建库。

| 组别 | [Qwen3-4B-Instruct-2507](../results/r14-pilot/q4.json) | [Qwen2.5-1.5B-Instruct](../results/r14-pilot/smp.json) |
|---|---:|---:|
| 固定风格 | 6 / 4 | 6 / 4 |
| 官方 prompt_memory 逐段 | 6 / 4 | 6 / 4 |
| 官方 metaprompt 逐段 | 0 / 0 | 0 / 0 |
| 官方 gradient 逐段 | 6 / 4 | 0 / 0 |
| 官方 gradient 三段合批 | 6 / 4 | 0 / 0 |
| 总计 | 24 / 16，原定 30 | 12 / 8，原定 30 |

| 资源 | 4B | 1.5B |
|---|---:|---:|
| 优化 HTTP 发送 / 200 / 有计量 | 40 / 40 / 40 | 28 / 22 / 22 |
| 优化输入 / 输出 token | 36,698 / 11,535 | 20,976 / 6,710 |
| 聊天 HTTP 发送 / 200 / 有计量 | 134 / 134 / 134 | 68 / 68 / 68 |
| 聊天输入 / 输出 token | 79,477 / 9,377 | 37,230 / 2,634 |
| 优化 HTTP 等待秒数 | 160.446 | 43.539 |
| 聊天 HTTP 等待秒数 | 148.285 | 26.390 |

HTTP 时间不包含启动及所有程序检查。小模型的 6 次 400 无 token 读数，不把缺测补成零。每份日志包含模型和服务程序 SHA-256、上游源码哈希、依赖版本、温度、种子、策略是否改变、逐臂时间和错误。没有额外尝试或中断重跑，两个程序都以状态 1 退出，原因是各自的至少一个方法出错，按既有先导协议继续执行其他方法后正常写出负面结果。

## 从失败确定下一轮问题

* 4B 的两条 metaprompt 轨迹均在第 5 次请求后抛出 IndexError。最后两次 HTTP 200 都以长度终止，没有合法工具名，最后一次要求输出 OptimizedPromptOutput。1.5B 的三个工具优化方法均出现两次连续长度终止，再收到 HTTP 400，抛出 OpenAIInvalidRequestError。这说明此配置的工具与长度兼容性有问题。未保留错误正文，无从确认 400 的精确服务端原因。不能把这些失败等同于算法不适应用户，也不能用另一种自己重写的提示冒充原算法得分。正式的同预算 / 原生调用对照需报告截断，另试更宽的输出预算。
* prompt_memory 在两模型上的最终策略各自跨两个场景完全相同。4B 的逐轮和批量 gradient 的最终文本有所不同。官方轨迹格式内部的随机标签也可能改变文本。文本不同不能判定策略优劣，文本相同也可能是合适选择。两者均不支持长期优越性。
* 更关键的是，36 个实际送入图的探针中，只有 12 个使用了更新的默认语气入口，其中包含固定对照。它们都是“项目延期”未指定方式的场合。指定倾听的 12 个探针全部用完三稿，没有交付，指定想办法的 12 个全部交付。后两类均未替换默认引导。因而失败不能直接归责 LangMem，成功也不能记为其提升。三种具体输入各只出现一种措辞，不能做 36 个独立用户的统计推断，更无共情评价。
* 程序另行加了[断点保护](../experiments/procedure/pilot_live.py)及[五项故障测试](../experiments/procedure/test_receipts.py)，不修改这次先导的原始回执。未决请求或中途退出不能跳过，工具名仅导出注册类别。[独立重数](../experiments/procedure/pilot_audit.py)按 10 个臂文件重建汇总，核对配置、输入、尝试、真实交付、是否使用策略和跨场景策略哈希，已分别与两份原始汇总核对。

## 复核

按[环境说明](../experiments/procedure/README.md)安装锁定依赖。要重跑此次旧图请使用上述 GitHub 检查点的代码和正确权重，选全新外部目录。当前工作分支包含后续修正，不能用新图覆写旧目录。每个模型运行两次命令中的相应一条。首次推理的两个目录均完整保留，不把随机或硬件的差异视作舞弊证据。

~~~powershell
& $lm -I -B experiments/procedure/pilot_live.py --model $model4 --server $server --out "$w/runs/r14-pilot-q4" --seed 1729
& $lm -I -B experiments/procedure/pilot_live.py --model $model15 --server $server --out "$w/runs/r14-pilot-smp" --seed 1729
# 以下使用新版分析器
& $lm -I -B experiments/procedure/test_receipts.py
foreach ($m in @('smp','q4')) {
  & $lm -I -B experiments/procedure/pilot_audit.py "$w/runs/r14-pilot-$m" "$w/audit-$m.json"
}
~~~

下一道检验是在[公开合成轨迹](R14P.md)中用同一个读者、同一段可见历史、相同可用设置和正反双顺序测行为。另做真实聊天图的端到端消融。三类实验的指标不得混排。
