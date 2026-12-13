# V1 编辑器的离线契约核查

方法和结论见 [R14_OPTIMIZER_AUDIT](../../research/R14_OPTIMIZER_AUDIT.md)。本目录的脚本只读输入，禁用 Python 套接字连接和子进程。不启动服务器，不调用模型，不进行 HTTP 回放。实际 V1 日志只能复算原有观测。没有这些日志也可运行最小测试。

## 最小测试

从仓库根目录运行。`$lm` 指向按 [procedure 安装说明](../procedure/README.md)准备的隔离 CPython 3.12 环境，含 [固定依赖](../procedure/requirements.txt) 与 [LangMem 指定源码](https://github.com/langchain-ai/langmem/tree/103dbd0c9e11eefd652e792bd4597aece8de2456)。验证时为 Windows CPython 3.12.10。脚本核验 [V1 固定运行信息](../../results/r14p/r14p-user_a-q4-all.json)、库版本和源码指纹。测试保留客户端的实际绑定与转换函数，未提供替代模型或传输层。

```powershell
$lm = "../../work/phase2/lm-lock/Scripts/python.exe"
& $lm -I -B -X utf8 experiments/optimizer_audit/minimal.py
```

期望两个类型边界的 `messages` 均为 1、`responses` 均为 0，直接读首项均为 `IndexError`。仅参数无效的类型边界出站有一个工具调用。必填可空字段的前置校验返回 `TypeError`。这些状态仅测试代码路径，不能当作 V1 某次模型输出。

## 原始归档在本机时复算

使用 [V1 的原始运行目录](../../research/R14_STAGE_1.md) 和 `3e51173` 对应的冻结源文件树，不能传入后续运行目录。只读取公开合成开发人物 `user_a` 的特征，原始对话、提取、策略、模型调用参数和逐条记录不在本目录中分发。新生成的运行不保证产生相同轨迹。以下路径为实验工作区相对布局，可改成对应归档目录。

```powershell
$inputs = @(
  "--root", "../../work/phase2/proc-public",
  "--run", "../../work/phase2/runs/r14p-user_a-q4",
  "--snapshot", "../../work/phase2/snapshot-3e51173"
)
& $lm -I -B -X utf8 experiments/optimizer_audit/reproduce.py @inputs
```

`reproduce.py` 会逐字核对以下两个聚合文件，统一为 LF 换行，任一不符即失败。也可单独调用 `audit.py @inputs` 或 `contract.py @inputs` 将对应脱敏 JSON 打到标准输出。

| 文件 | 检查项 | SHA-256 |
|---|---|---|
| [receipts.json](receipts.json) | 六组历史编辑的预算、失败、回退和读出摘要 | `f175a7c7d2575afa19018b154f4ce267f31e65be683a831bc4a351524dda3395` |
| [contract.json](contract.json) | 原生工厂、提取器工具绑定、六种配置首请求指纹与类型边界 | `1ec2c7e1c3beff7c8c8056afb5c5b3c1b72566e7314a8b7f01fcd4d75e3de5dd` |

## 可选服务程序核对

`server_fingerprint.py` 只将二进制当作文件计算哈希。可额外传入 [1579b0254](https://github.com/ggml-org/llama.cpp/commit/1579b02545274244eb159d204218d8dfab37baf0) 的源码目录，以核对七个官方源文件的 Git blob SHA-1。原核查已直接校验 V1 的本地二进制，官方文件通过仓库接口逐个核查。原核查没有本地完整源码树，单传二进制时 `local_source_blobs_checked` 为 0。

```powershell
& $lm -I -B -X utf8 experiments/optimizer_audit/server_fingerprint.py --binary $server
& $lm -I -B -X utf8 experiments/optimizer_audit/server_fingerprint.py --binary $server --source $llamaSource
```
