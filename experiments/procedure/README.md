# R14　程序性记忆

[设计和源码审查](../../research/LANGMEM.md) · [用户提供的先导框架](../echo_langmem/README.md) · [公开合成轨迹的适配器](../procedure_public/README.md)

## 建立独立环境

从仓库根目录运行，路径由使用者决定，建议置于仓库外。正式实验在 CPython 3.12.10、Windows x64、原始 LangMem 103dbd0 进行。安装可联网，运行只用回环端口及本机已有的权重。若已安装其他版本，不要覆盖它。

~~~powershell
$w = Resolve-Path '../../work/phase2'
$src = "$w/langmem-upstream"
$lm = "$w/lm-lock/Scripts/python.exe"
git clone --no-checkout https://github.com/langchain-ai/langmem.git $src
git -C $src -c core.autocrlf=false checkout --detach 103dbd0c9e11eefd652e792bd4597aece8de2456
py -3.12 -m venv "$w/lm-lock"
& $lm -I experiments/procedure/verify_source.py $src --constraints "$w/lm-pins.txt"
& $lm -m pip install -c "$w/lm-pins.txt" -r experiments/procedure/requirements.txt $src
& $lm -m pip check
& $lm -B -I experiments/procedure/verify_source.py $src --strict
~~~

全环境冻结源自运行时。uv.lock 没列出的 NumPy、SciPy 等由本项目另行记录。源文件验证时，按路径排序，逐个拼接相对路径、空字节与规范化为 LF 的文件内容 SHA-256 原始 32 字节，再取 SHA-256，结果为 545495f5d02a283e3ea7c8c40102565a646969a97ab79e527369b0f765e2ad82。单凭包名或版本号不能跳过核验。

## 不发模型请求的接口检验

~~~powershell
$env:LANGSMITH_TRACING = 'false'
$env:LANGCHAIN_TRACING_V2 = 'false'
Push-Location $src
& $lm -B -m pytest -q -p no:cacheprovider tests/test_search_memory_tool.py tests/short_term
Pop-Location
& $lm -I -B experiments/procedure/test_langmem_contract.py
& $lm -B experiments/echo_langmem/test_pilot.py
~~~

## 原版先导试验的实测

将 $server 和 $model 指到已核实的本地 llama-server 和 Qwen GGUF。需要 JSON Schema 与工具调用。程序创建一次性隔离服务，温度 0、每次输出上限 512、上下文 12288。保留来自原先导的同一对合成前缀及五组调用，更新器用原生轨迹列表，内部可能生成随机会话标记。不要同时运行多份以免显存竞争。脚本自行启动和关闭服务，无需配置付费服务或密钥。

~~~powershell
& $lm -I -B experiments/procedure/pilot_live.py --model $model --server $server --out "$w/runs/r14-pilot-q4" --seed 1729
~~~

一次运行有 2 个场景、5 种策略和每种 3 个图探针。保留原脚本的失败规则，某一策略抛错会记失败并继续其他策略，最终进程可非零退出。恢复前检查 summary.json 和各臂记录。加 `--resume` 只会运行同一签名下缺失的整臂，禁止改写既有失败。原始脚本目的为开发。使用了真实的本地模型也不改变其合成历史、极小样本、风格注入和新建数据库的边界。手工检查操作数据时只使用本次隔离的合成记录。提交汇总时不要携带请求体、回复或提示正文。

根目录的研究脚本按需要单独指定 Python 环境，与 Echo 应用环境隔离。
