# 同一偏好单元能否得到外部佐证

[MemPABench 数据卡](https://huggingface.co/datasets/mempabench/mempabench-traces/blob/8512718161b8d7119221ee537a66efcebc15fb7c/README.md)提供的模拟轨迹，按 CC BY 4.0 署名。数据来自 MemPABench 作者，固定版本 `8512718161b8d7119221ee537a66efcebc15fb7c`。此处保留公开文件清单、目录元数据和检查程序。未分发轨迹、题面、逐题标签和模型输出。原[统一评分失败](../../research/PRE_RELEASE_R14_PARTIAL.md)的现场只读保留。

独立核查者在已知原包缺失的位置和目录结构后，先在本地写入[选择方案](protocol.json)，再匿名下载同版同人物、同记忆条件按路径排序的前两个其他模型包。方案原字节 SHA-256 为 `16853463d176bcb4fd1b58a7efd1c7fd8e3888353952398577d8114c5af17233`。这是下载前的本地记录，公开时间晚于该次核查。对照模型为 OpenAI 和 Qwen，均通过 SHA-256 及长度验证，未启用备用包。外部数据不进入原报告或全候选分析。核验脚本逐条比对，不读取助手预测，不对候选赋予概率。

|同版核对，每包三轮|分子 / 分母|
|---|---:|
|共享的真实标签字节一致|192 / 192|
|探针身份、上下文、属性和有序菜单相同|198 / 198|
|用户发言逐字相同|0 / 186|
|环境消息相同|12 / 12|
|额外两包目标标签全体字节一致|6 / 6|

`fin_13` 在三个包共九个问法，去首尾空白后也互不相同。六份额外记录提供同一偏好单元的佐证，不能证明指定原包给这句问话提供了同一标签。各副本共享生成过程，不能当作六次独立人工标注。[原始文件索引](https://huggingface.co/datasets/mempabench/mempabench-traces/tree/8512718161b8d7119221ee537a66efcebc15fb7c/traces/user_c)中 DeepSeek 条件的原包保留缺失状态。

## 复核步骤

从仓库根目录复制整份本目录到一个新的仓库外临时目录。`$data` 为已校验的 R14P-3 正式数据目录，只需其中的 `SHA256SUMS` 和 `user_c.tar.gz`。`fetch.py` 需要联网访问固定的公开文件，`audit.py` 可以在已核验的副本中离线执行。脚本在其自身目录写回执。请保留原始 JSON 和清单的换行字节。

~~~powershell
$repo = (Get-Location).Path
Copy-Item -Recurse experiments/procedure_trace $tempTrace
& $py -I -B -X utf8 "$tempTrace/fetch.py" $data
if ($LASTEXITCODE) { throw "Check public artifacts" }
& $py -I -B -X utf8 "$tempTrace/audit.py" $data $repo
~~~
