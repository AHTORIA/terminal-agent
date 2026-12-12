# Terminal Agent

## Echo Studio · 长期陪伴研究分支

从仓库根目录运行 `python -m streamlit run app.py --server.address 127.0.0.1`。使用普通聊天即可写入和更新记忆。默认临时会话，跨天使用请在侧栏创建长期档案并私下保管恢复码。服务器保存明文 SQLite，模型会收到本轮内容和相关证据。

[研究报告及实测结果](research_outputs/echo-continuity/reproduction_report.md) · [跨季度对话](research_outputs/echo-continuity/demo.md) · [档案、删除与关怀](docs/echo-profiles.md) · [本地模型和一键评测](research_outputs/echo-continuity/environment_report.md)

Run the paired offline benchmarks with `python examples/emotional-companion/trials/suite.py --split all --out work/replay-01` after installing the root requirements. The longitudinal scenarios are synthetic. The live probes are optional and use a local Qwen server.

[![Regression tests](https://github.com/AHTORIA/terminal-agent/actions/workflows/regression.yml/badge.svg?branch=main)](https://github.com/AHTORIA/terminal-agent/actions/workflows/regression.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB)](https://www.python.org/downloads/)
[![LangGraph 1.2.25](https://img.shields.io/badge/LangGraph-1.2.25-276749)](https://pypi.org/project/langgraph/1.2.25/)
[![License MIT](https://img.shields.io/badge/License-MIT-555555)](LICENSE)

A terminal-based multi-agent assistant for studying **how conversational memory changes across sessions**. Four roles share one real language model. The Planner sets a response goal, Memory decides which preferences to store, the Executor writes a draft, and the Critic reviews it before the user sees it.

A useful first experiment takes two sessions. Tell the assistant “I prefer short replies,” then “I feel tired today.” Inspect the stored quote with `/memory`, restart the process and ask what reply style you prefer. The SQLite row and the terminal trace give you two distinct observations: what the system stored and what the model did with it.

[Quick start](#quick-start) · [Architecture](#architecture) · [Terminal demo](#terminal-demo) · [Regression tests](#regression-tests) · [中文指南](README.zh-CN.md)

## V4.0 grounded companion and mock tools

**Echo Studio** brings the V4 graph into the browser with session-isolated SQLite memory, live node events, and typewriter playback after review. [Web entry point](app.py) · [Deploy on Streamlit Community Cloud with screenshots (中文)](docs/streamlit-cloud.md)

点击「听首歌」，应用会先问「你想听哪一首？」。输入「帕萨卡利亚」后，点回复下方的 ▶ 即可播放。也可以直接发送「今天想听帕萨卡利亚」。在同一对话里说「再放一遍」会调出自己上次点的歌。打开新会话或点击「新对话」后需要重新选歌。[录音来源与授权](assets/audio/README.md)

在侧栏展开「导入聊天记录」，可粘贴「说话人：内容」文本或上传 UTF-8 TXT / JSON。JSON 支持消息数组和含 `messages` 数组的对象，每条消息使用 `role/content` 或 `speaker/text`。单次最多 300 条、12,000 字。导入后可以追问、总结或请助手草拟回复，回答会附上原说话人与引文。启用参考时，记录会随提问发送给已配置的模型，仅保留在当前网页会话。关闭参考可恢复普通聊天；移除记录或开始新对话会解除关联。历史引用不会写入 SQLite 的个人记忆。

Run the upgraded companion from `examples/emotional-companion`. Personal recall uses quoted SQLite evidence, the Critic gates publication on `Fact_Accuracy`, and tool actions have per-turn receipts. A fifth LangGraph node can follow up on a dated task in a later conversation. Both music and reminders are local mocks. [Companion CLI, architecture and setup](examples/emotional-companion/README.md) · [CLI traces and SQLite observations](examples/emotional-companion/tests/results/v4-live.txt)

## Quick start

Clone the repository, or open a terminal in the unpacked source directory containing `main.py`.

```sh
git clone https://github.com/AHTORIA/terminal-agent.git
cd terminal-agent
```

Use Python 3.10 or later. The following commands use the virtual environment's interpreter directly.

| Step | Windows PowerShell | macOS / Linux |
| --- | --- | --- |
| Create the environment | `py -3 -m venv .venv` | `python3 -m venv .venv` |
| Install dependencies | `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` | `.venv/bin/python -m pip install -r requirements.txt` |
| Create the initial configuration | `Copy-Item .env.example .env` | `cp .env.example .env` |

Choose one backend and save its settings in `.env`. Variables exported by your shell take precedence.

### Local Qwen

Install and start Ollama. If launching the service manually, run `ollama serve` in a second terminal. Fetch the model once with the following command. [Ollama installation](https://ollama.com/download) · [Qwen2.5 1.5B](https://ollama.com/library/qwen2.5:1.5b)

```sh
ollama pull qwen2.5:1.5b
```

```dotenv
OPENAI_BASE_URL=http://127.0.0.1:11434/v1
OPENAI_API_KEY=ollama
OPENAI_MODEL=qwen2.5:1.5b
```

A Windows copy provisioned with the Qwen GGUF at `.local/qwen.gguf`, a llama.cpp runtime at `.local/bin/` and the virtual environment can also launch directly with `.\start.cmd`. For that mode, leave `.env` absent and the three provider variables unset. The launcher starts a loopback server and shuts it down on exit. For a fresh clone, use the Ollama instructions above. [Local launcher](core/local_backend.py)

### OpenAI-compatible API

For DeepSeek, enter your own API key and an available model ID. The SDK appends `/chat/completions` to the base URL. Other compatible providers use the same three settings. [DeepSeek API guide](https://api-docs.deepseek.com/)

```dotenv
OPENAI_BASE_URL=https://api.deepseek.com
OPENAI_API_KEY=your-provider-key
OPENAI_MODEL=deepseek-flash
```

Start the CLI with `.\.venv\Scripts\python.exe main.py` on Windows or `.venv/bin/python main.py` on macOS / Linux. Enter one message per line. Use `/memory` to read saved preferences and `/exit` to quit. A successful turn normally makes four model requests. Each hosted request carries the context needed by that role.

## Architecture

```mermaid
flowchart TD
    U([User message]) --> P[Planner]
    P -->|Plan ready| M[Memory]
    P -->|Model failure| F([End turn with error])
    M -->|Read and upsert preferences| DB[(SQLite)]
    DB -->|Stored quotes| M
    M -->|Retrieved preferences or available context| E[Executor]
    E -->|Draft ready| C[Critic]
    E -->|Model failure| F
    C -->|Approved or revised| R([Reviewed reply])
    C -->|Review unavailable or invalid| D([Draft marked unreviewed])
```

**Memory evolution.** The extractor proposes a topic key and a quote from the current message. The writer checks that the quote occurs in a candidate preference statement. A new key inserts a row, a correction for the same key replaces the quote and advances its revision, and replaying the same key and quote leaves it unchanged. Memory commits before generation. The default store is `data/memory.sqlite3`. [Extraction and grounding](core/nodes.py) · [SQLite transactions](core/memory.py)

**Reflection.** The Critic receives the current request, recent dialogue, retrieved preferences and the Executor's draft. It has one pass to accept or rewrite the answer. If review fails, the CLI labels the draft as unreviewed. A Planner or Executor failure returns control to the input prompt. [Graph routing](core/graph.py)

**Context limits.** The CLI keeps up to six recent complete turns within a 6,000-character history budget. Each generation or review receives up to 24 recently updated preferences. Preference recognition uses explicit English and Chinese cues, so indirect statements can be missed. Topic-key selection and review quality depend on the configured model. [State schema](core/schema.py) · [CLI](main.py)

## Terminal demo

Text rendering of a real Windows run with Qwen2.5-1.5B-Instruct Q4_K_M via llama.cpp. The Chinese console text is translated into English, with timestamps and turn IDs omitted. Timings describe this run.

```text
You> I prefer short replies.
Planner    1.56s   Plan ready
Memory     1.58s   Wrote 1 preference, loaded 1
Executor   1.19s   Draft ready
Critic     1.59s   Review passed
Agent> Okay, I'll try to keep my answers short. Is there anything I can help you with?

You> I feel tired today.
Planner    0.84s   Plan ready
Memory     0.33s   Wrote 0 preferences, loaded 1
Executor   1.02s   Draft ready
Critic     1.22s   Review passed
Agent> I understand you're tired today. I hope you can get some rest. Can I help with anything?
You> /exit
```

A second process opened the same database with an empty conversation history.

```text
You> Do you remember what kind of replies I prefer?
Memory     1.17s   Wrote 0 preferences, loaded 1
Agent> Okay, I'll try to keep my answers short and clear. Is there a particular question or topic you'd like me to focus on?
You> /memory
  reply_length  I prefer short replies.
```

For a research demo, repeat these steps with a fresh `MEMORY_DB` path, then reuse it in the second process. Record the model ID, backend, project commit, original quote and recalled answer. The trace establishes persistence for that run. An estimate of recall accuracy or the Critic's effect on answer quality would require multiple cases and a comparison condition.

## Regression tests

Run the following command with the project virtual environment active. The suite exercises the compiled graph and real temporary SQLite databases with controlled model responses. It needs no model download or API key.

```sh
python -m unittest discover -s tests -p "test_*.py" -v
```

| Case | Observable outcome |
| --- | --- |
| Reopen, replay and correct a preference | A second store instance reads the original row. Replaying it changes zero rows. A correction updates the same topic. |
| Malformed extraction JSON | Previously stored context reaches the Executor, and a valid Critic revision becomes the final reply. |
| Unsupported quote and review timeout | The quote is discarded, the draft survives, and its review flag stays false. |
| Executor failure | The graph ends the turn before calling the Critic. |
| Unreadable memory store | Generation and review still complete for the current turn. |
| Temporary mood or recall question | Neither input can overwrite the stored reply-length preference in the regression cases. |

GitHub Actions runs the suite on pushes and pull requests using Ubuntu with Python 3.10 and 3.12, and Windows with Python 3.12. The workflow is also available for manual runs. [Workflow](.github/workflows/regression.yml) · [Test cases](tests/test_graph.py)

## 记忆检索机制优化与 A/B 对照实验

在[情感陪伴示例](examples/emotional-companion/)中，用户先说“请叫我青柚七号。以后回复不超过10字”，之后在一个空历史会话中要求用约定的称呼问好。原版依赖模型选择检索词；模型只查称呼时，Critic 就看不到数据库里的字数上限。新版会按当前用户精确读取长期偏好 `reply_length`，在最多 5 条检索结果中为它保留一个位置。本轮刚写入的偏好通过 `extracted_memories` 传递。

用原版 `4c28d95` 和本次改动各跑三个条件。两组使用独立的临时 SQLite 库，预置相同的两条事实，固定计划、首稿和检索词 `["preferred_name"]`。以下分数与重写正文来自本机 Qwen3-4B-Instruct-2507（Q4_K_M），计数包含标点、忽略空白。[逐稿原始结果](examples/emotional-companion/tests/results/reply-length-ab.json)

| 条件 | A · 只查模型选出的词 | B · 额外召回长期长度偏好 |
| --- | --- | --- |
| 上限 10 字，首稿 11 字 | 只召回称呼，100 分通过，交付超长稿 | 召回称呼和上限，100 − 30 = 70 分，打回重写；8 字新稿得 100 分并通过 |
| 上限 10 字，首稿恰好 10 字 | 100 分通过 | 100 分通过 |
| 用户本轮放宽到 50 字，首稿 11 字 | 100 分通过 | 读到旧偏好，本轮明确要求优先，100 分通过 |

超长首稿是“青柚七号，见到你真高兴”，B 组最终交付“青柚七号，你好呀”。这组受控实验验证了从记忆召回到 Critic 判分、Executor 重写的路径。三个条件不能估计自然对话中的漏检率或用户满意度。

CI 在 Ubuntu 和 Windows 上运行离线回归用例。真实模型实验独立运行，使用仓库提供的[对照脚本](examples/emotional-companion/tests/probe_reply_length.py)；其 `--example` 参数可选择要测量的示例源码版本。

## License

The project source is available under the MIT License. Model weights and inference runtimes are obtained separately under their upstream licenses. [Project license](LICENSE) · [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) · [llama.cpp](https://github.com/ggml-org/llama.cpp)
