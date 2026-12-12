# 运行环境与复现

2026-12-13 本机观测。Windows 11 AMD64，Python 3.12.10，SQLite 3.49.1，24 个逻辑 CPU，NVIDIA GeForce RTX 5060 Laptop GPU，8151 MiB，驱动 591.91。使用已有独立 Web 虚拟环境，pip check 通过。LangGraph 1.2.25、langchain-openai 1.8.8、OpenAI 2.54.0、Pydantic 2.14.4、python-dotenv 1.2.4、Streamlit 1.52.2 与[根依赖文件](../../requirements.txt)相符。静态依赖工具同时检查了 Python 3.10 对应的 langchain-openai 1.7.4，当前解释器不适用这条条件。

## 不需要模型的检查

从仓库根目录，使用 Python 3.12。安装依赖需要包源，执行以下离线评测不会请求模型。首次复现请完整克隆并切到 research/echo-continuity，保留 c460743 的 Git 历史。

```sh
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux 改用 source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests
cd examples/emotional-companion
python -m unittest discover -s tests
cd ../..
python examples/emotional-companion/trials/suite.py --split all --out work/replay-01
```

换一个空目录重跑，避免覆盖上次结果。脚本通过 git archive 只读提取原始 core，逐进程加载成对版本，验证路径、数据摘要和来源。无 Git 历史时，可传 `--baseline <原版的examples/emotional-companion目录>`。默认只跑 dev，`--split both` 跑第一阶段的两个集合，`--split all` 包含后增的 stress。规模探针只随第一个集合执行。可以从根目录仅做验分。

```sh
python examples/emotional-companion/benchmarks/memory/audit.py work/replay-01/holdout-base.json work/replay-01/holdout-full.json
```

[评分协议](../../examples/emotional-companion/benchmarks/memory/README.md)和[逐轮证据](results/)含全部来源、检索原话和延时。对照基线使用相同脚本、同一解释器和同一输入，默认三次重建数据库，另跑一次内存测量。只有语言模型被模拟的部分才称为离线。

### 一条命令复核首次测试和消融

在完整克隆的分支根目录执行以下命令。浅克隆和 GitHub 源码 ZIP 缺少所需的历史对象。

```sh
python examples/emotional-companion/trials/frozen.py --out work/first-evidence
```

脚本通过 Git 只读导出原版 c460743、第一次留出的 0d8eece 和压力测试的 d4eff9d。分别跑原版、候选及三种消融，重新计分，再逐项比对源文件摘要、输入摘要、逐轮预测和指标。十份结果均已在本机复核一致。耗时与内存因机器而异，不要求逐字相同。这项检查只复现证据层，真实模型另行运行。

本报告使用 GitHub 的提交编号。GitHub 连接器重新生成了提交对象，各阶段文件树与本地实验版本逐一核对，原编号保存在相应提交的 Local checkpoint 行。

## 可选的真实本地推理

模型是已有的 Qwen3-4B-Instruct-2507-Q4_K_M.gguf，SHA-256 为 `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`。llama-server.exe 的 SHA-256 为 `7398415776427543d9c123a8473f20890f310d72cf6cc7500cf54266c6558ff6`。不在仓库内再分发权重或运行时。沿用 GGUF 内的分词器与聊天模板，单并发、12,288 上下文、温度 0、种子 42，默认未启用深度核验。实际输出随推理实现、浮点执行、缓存及环境变化。相同种子也观测到了不同回复。

仅在可信本机上临时开启供合成测评使用的回环服务。脚本把地址固定在 127.0.0.1 的 18776 端口，端点需支持 JSON Schema。不要使用外部 API。以下命令中的 MODEL.gguf 和 llama-server 替换为实际文件。评测完关闭服务。

```sh
llama-server -m MODEL.gguf --host 127.0.0.1 --port 18776 -c 12288 -np 1 -ngl 99 --temp 0 --seed 42 --alias echo-qwen
```

在另一个终端从仓库根目录执行。以下假设 ../baseline 为 c460743 的完整源代码。也可用 `git archive -o base.zip c460743` 后独立解压获得。

```sh
python examples/emotional-companion/trials/dialogue.py --source ../baseline/examples/emotional-companion --live --out dev-original.json
python examples/emotional-companion/trials/dialogue.py --live --out dev-candidate.json
python examples/emotional-companion/trials/blind_dialogue.py --source ../baseline/examples/emotional-companion --live --out blind-original.json
python examples/emotional-companion/trials/blind_dialogue.py --source examples/emotional-companion --live --out blind-candidate.json
python scripts/web_profile_smoke.py
```

盲测输出文件必须尚不存在。两套对话都不使用外部裁判。网页冒烟测试在临时档案中使用普通聊天入口，模型是真实本机 Qwen。它不打开用户原有档案。三份实跑记录分别保存在 [results/live](results/live/)。

## 自己使用

* 现有模型端点可按[档案指南](../../docs/echo-profiles.md)运行。CLI 仍支持 --user-id、--db 和 /retry，新增 /memory、/forget 来源轮次、/clear confirm、/care on、/care off。命令行的本地用户 ID 不提供服务端鉴权。
* 本地 GGUF 可用 `python scripts/local_echo.py --server <llama-server路径> --model <GGUF路径>`。启动器只绑定回环地址，生成本次进程用的临时凭证。Ctrl+C 退出。加 --smoke-test 仅做模型和网页健康检查。存在会覆盖本机模型的 Streamlit Secrets 时，启动器退出并提示使用独立环境。
* --deep-audit 或 Web 的 ECHO_DEEP_AUDIT=1 会增加调用，默认不开启。若用户另配按量计费的模型，则常规图中的多节点请求也有成本。
