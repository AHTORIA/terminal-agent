# 终端里的 LangGraph 多智能体助手

## Echo Studio 长期陪伴

网页使用 `examples/emotional-companion`。跨会话记忆可在侧栏自愿开启，默认临时。阅读[档案说明](docs/echo-profiles.md)、[实验报告](research_outputs/echo-continuity/reproduction_report.md)、[本地运行与评测](research_outputs/echo-continuity/environment_report.md)。根目录终端助手仍可独立使用。

[English README](README.md) · [六项回归测试](tests/test_graph.py) · [GitHub Actions](.github/workflows/regression.yml) · [MIT 许可证](LICENSE)

在终端输入一句话，Planner 确定回答目标，Memory 读取 SQLite 并提取本轮偏好，Executor 生成草稿，Critic 复核并返回最终回复。四个节点各有独立的系统提示词，共用你选定的对话模型。正常一轮发起四次 Chat Completions 请求，使用云服务时计入该账号的用量。

## V4.0 情感陪伴

进入 `examples/emotional-companion` 运行五节点版本。它使用 SQLite 原文回答回忆问题，按 `Fact_Accuracy` 拦截无据实体，并可模拟播放音乐、设置提醒，在后续对话中关怀待办。[运行与架构](examples/emotional-companion/README.md) · [真实对话记录](examples/emotional-companion/tests/results/v4-live.txt)

## 在这台 Windows 电脑上直接运行

打开项目目录，双击 `start.cmd`，或在该目录的 PowerShell 运行下面的命令。

```powershell
.\start.cmd
```

本机交付目录已安装 Python 依赖，并配有 Qwen2.5-1.5B-Instruct Q4_K_M 和 llama.cpp。首次使用可以直接输入中文。每次启动会在回环地址加载模型，退出时关闭本次启动的服务。使用这一入口无需填写云端密钥。配置了自己的 `.env` 或导出了 `OPENAI_*` 三项中的任一项时，程序优先使用显式配置。

## 把源码 ZIP 安装到另一台电脑

解压后进入含有 `main.py` 的目录。源码包很小，模型由你选择的云服务或本地 Ollama 提供。请先安装 Python 3.10 或更新版本。Windows 可以用 `py -3 --version` 查看，macOS / Linux 可以用 `python3 --version` 查看。

**Windows PowerShell**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

**macOS / Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
nano .env
```

以下配置选一组填入 `.env`，保存后重启程序。文件应与 `main.py` 同级，Windows 上请确认文件名为 `.env`。已经导出的同名环境变量优先于文件中的值。

### 选项 A · DeepSeek

```dotenv
OPENAI_API_KEY=换成你自己的DeepSeek密钥
OPENAI_BASE_URL=https://api.deepseek.com
OPENAI_MODEL=deepseek-flash
```

密钥来自 DeepSeek 开放平台。基址填到域名即可，SDK 会追加 `/chat/completions`。模型名按账号可用型号填写。[DeepSeek 官方调用示例](https://api-docs.deepseek.com/)

### 选项 B · 本地 Ollama

先安装并启动 Ollama。桌面应用已经运行时，直接下载模型。如果在 Linux 上手动启动服务，可先在单独的终端运行 `ollama serve`，保持该窗口打开。[Ollama 安装](https://ollama.com/download)

```text
ollama pull qwen2.5:1.5b
ollama list
```

把 `ollama list` 显示的完整模型名填入 `OPENAI_MODEL`。本地 Ollama 的 OpenAI 兼容入口使用 `/v1`，API Key 填 `ollama` 即可。WSL 或容器内运行 Python 时，基址需要指向从该环境能够访问的 Ollama 主机。[Ollama 兼容接口](https://docs.ollama.com/api/openai-compatibility) · [Qwen2.5 模型](https://ollama.com/library/qwen2.5)

```dotenv
OPENAI_API_KEY=ollama
OPENAI_BASE_URL=http://127.0.0.1:11434/v1
OPENAI_MODEL=qwen2.5:1.5b
```

### 其他 OpenAI 兼容服务

同样填写密钥、基址和模型 ID。服务需要支持 `POST /chat/completions`、system/user 消息，并在 `choices[0].message.content` 返回文本。例如，Kimi 中国区可填 `https://api.moonshot.cn/v1`，模型 ID 按控制台填写。程序使用基础文本接口，记忆提取的 JSON 由 Pydantic 在本地校验。[Kimi 快速开始](https://platform.kimi.com/docs/get-api-key) · [OpenAI Python SDK](https://github.com/openai/openai-python)

## 启动与输入

Windows 在项目目录运行 `.\.venv\Scripts\python.exe main.py`，macOS / Linux 运行 `.venv/bin/python main.py`。如果已经激活虚拟环境，两边都可以使用 `python main.py`。

输入一行文字并回车。终端依次打印节点名、耗时和处理结果，然后显示 `Agent>`。输入 `/memory` 可直接查看数据库里的偏好，输入 `/exit`、按 Ctrl+C 或发送 EOF 可结束对话。

### 一段实测对话

以下内容来自本机 Qwen 的两次独立启动。为方便阅读，日志只保留节点名、耗时和结果。

```text
你> 我喜欢简短的回答。
Planner    1.45s  规划完成
Memory     1.48s  写入 1 条，载入 1 条偏好
Executor   1.27s  回复已生成
Critic     1.62s  复核通过
Agent> 好的，我会尽量提供简短的回答。有什么问题我可以帮助你吗？

你> 我今天很累
Planner    0.97s  规划完成
Memory     0.47s  写入 0 条，载入 1 条偏好
Executor   1.36s  回复已生成
Critic     1.58s  复核通过
Agent> 我明白你今天很累，希望你能好好休息。有什么我可以帮助的吗？
你> /exit
已退出。
```

再次启动程序，此时会话历史为空，仍使用同一个 SQLite 数据库。

```text
你> 你记得我喜欢什么样的回答吗？
Planner    1.23s  规划完成
Memory     1.66s  写入 0 条，载入 1 条偏好
Executor   1.72s  回复已生成
Critic     2.06s  复核通过
Agent> 好的，我会尽量提供简短而明确的回答。有什么具体的问题或主题需要我关注的吗？
你> /memory
  reply_length  我喜欢简短的回答。
```

## 会话与记忆

- 最近 6 轮成功对话保存在当前进程中，上下文取最近的完整轮次，总计最多 6000 个字符。退出后清空这部分历史。
- Memory 先寻找包含中英文偏好或长期指示的陈述句，例如“我喜欢…”“以后请…”或“I prefer…”。模型负责摘取偏好并识别主题，程序校验 JSON、字段类型和原文，再在 SQLite 事务内写入或更新。重复提交相同主题和内容不会新增记录。含蓄表达或其他语言的偏好可能只保留在当前对话中。
- 默认数据库为 `data/memory.sqlite3`，重启后仍可读取。生成和复核时传入最近更新的 24 条偏好。Memory 节点在 Executor 前提交，因此即使随后生成失败，已经写入的偏好仍然可用。
- 每份数据库对应一位本地使用者。需要切换使用者时，在 `.env` 为 `MEMORY_DB` 指定另一条路径。接入云服务时，生成请求包含当前输入、近期对话和载入的偏好。

## 断线和故障

| 终端现象 | 程序行为与排查方法 |
| --- | --- |
| 规划或生成失败 | 显示本轮失败原因，终端继续接收下一条输入。连接失败时检查服务进程和基址。 |
| HTTP 401 / 403 / 404 / 429 | 分别检查密钥、权限、基址与模型名、额度或限流。修正 `.env` 后重启，临时限流可稍后重新输入。 |
| 记忆提取失败，或引文缺少原文佐证 | 保留已读取的偏好，跳过无原文佐证的条目。 |
| 数据库读写失败 | 屏幕提示哪一步失败，本轮继续生成。检查数据库目录权限和可用空间。 |
| 复核失败 | 终端标记 `Agent（未复核）>`，保留 Executor 已经生成的回复。 |
| 超时或输出截断 | 可设置 `LLM_TIMEOUT_SECONDS=120`。超时按每次请求计算。输出截断时可缩短输入或调整服务端输出上限。 |

默认日志输出到标准错误流，记录轮次 ID、节点、耗时及降级状态。默认超时为 90 秒，SDK 对可重试错误最多重试一次。设置 `LLM_MAX_RETRIES=0` 可关闭自动重试。每次可输入 4000 个字符。

本机预装版使用服务端 JSON Schema 约束 Memory 和 Critic 的输出。使用其他兼容服务时默认通过提示词请求 JSON；若该端点支持 `response_format.type=json_schema`，可设置 `LLM_JSON_SCHEMA=1`。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| `core/schema.py` | Pydantic 图状态、历史消息和偏好结构 |
| `core/llm_client.py` | 读取配置，调用 OpenAI SDK，转换接口错误 |
| `core/memory.py` | SQLite 持久化、按主题去重更新和读取 |
| `core/nodes.py` | 四个节点的提示词、模型调用和降级行为 |
| `core/graph.py` | 编译 LangGraph 及失败分支 |
| `main.py` | 终端循环、节点状态和多轮上下文 |
| `core/local_backend.py` | 为本机预装版启动并回收临时模型服务 |

回归测试可在项目目录运行 `python -m unittest discover -s tests -v`（使用项目虚拟环境）。测试会在临时数据库中制造格式、网络和存储故障。要验证自己的模型端点，可在同一数据库上连续启动两次，第一次告诉助手一项偏好，第二次询问它记住了什么。
