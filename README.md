# Terminal Agent

[![Regression tests](https://github.com/AHTORIA/terminal-agent/actions/workflows/regression.yml/badge.svg?branch=main)](https://github.com/AHTORIA/terminal-agent/actions/workflows/regression.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB)](https://www.python.org/downloads/)
[![LangGraph 1.2.25](https://img.shields.io/badge/LangGraph-1.2.25-276749)](https://pypi.org/project/langgraph/1.2.25/)
[![License MIT](https://img.shields.io/badge/License-MIT-555555)](LICENSE)

A terminal-based multi-agent assistant for studying **how conversational memory changes across sessions**. Four roles share one real language model. The Planner sets a response goal, Memory decides which preferences to store, the Executor writes a draft, and the Critic reviews it before the user sees it.

A useful first experiment takes two sessions. Tell the assistant “I prefer short replies,” then “I feel tired today.” Inspect the stored quote with `/memory`, restart the process and ask what reply style you prefer. The SQLite row and the terminal trace give you two distinct observations: what the system stored and what the model did with it.

[Quick start](#quick-start) · [Architecture](#architecture) · [Terminal demo](#terminal-demo) · [Regression tests](#regression-tests) · [中文指南](README.zh-CN.md)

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

## License

The project source is available under the MIT License. Model weights and inference runtimes are obtained separately under their upstream licenses. [Project license](LICENSE) · [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) · [llama.cpp](https://github.com/ggml-org/llama.cpp)
