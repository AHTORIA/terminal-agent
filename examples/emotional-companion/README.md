# LangGraph 情感陪伴示例

这是一套可以在终端运行的四节点对话系统。你可以观察用户陈述何时写入 SQLite、一条旧记忆来自哪一轮，以及草稿为什么被退回。

```mermaid
stateDiagram-v2
    [*] --> Planner
    Planner --> Memory
    Memory --> Executor
    Executor --> Critic
    Critic --> Executor: 低于 80 分且未满三稿
    Critic --> Delivered: 达到 80 分
    Critic --> Exhausted: 第三稿仍低于 80 分
    Delivered --> [*]
    Exhausted --> [*]
```

## 运行

进入本示例目录，安装依赖。设置环境变量 `OPENAI_MODEL` 和 `OPENAI_API_KEY`。使用自托管端点时，另设 `OPENAI_BASE_URL`，指向支持 Chat Completions 和结构化输出的服务。本机免鉴权的回环端点可省略密钥。

```shell
python -m pip install -r requirements.txt
python main.py --user-id demo --db data/memory.sqlite3 --show-memory
```

输入 `/exit` 结束会话。再次启动时使用相同的用户 ID 和数据库路径即可检索已存记忆。交互模式下，执行失败后输入 `/retry` 会复用原轮次。用户 ID 适用于本地 CLI；部署为多人服务时，应用层需从已认证的会话注入该值。

## 记忆与审查

Memory 使用本轮用户原话作为新增事实的依据。每次查询先取当前用户已保存的长期长度偏好 `reply_length`。用户明确提到《项目名》或《作品名》时，已保存事实中的完整标题优先，其余位置按字段名和原文关键词排名，总计最多五条。本轮新增或更正的偏好只出现在提取结果中。记忆和轮次回执在同一 SQLite 事务内提交，相同用户重试同一轮会读回原结果。[长度偏好 A/B 记录](tests/results/reply-length-ab.json)

“《星桥》的会场改为月桂厅”这样的事实按用户、标题和属性保存。两个项目可各自拥有同名属性，读取时保留用户原话和来源轮次。该设计借鉴了 Agentic LongLive 在当前提示点名实体时提供其状态卡的做法。[论文 §2.3](https://arxiv.org/html/2611.34907v1#S2.SS3)

Critic 从本轮输入和已传入的记忆中识别长度要求，给出内容基础分。只有“简短”或“简单确认”而无具体数值时，本实现采用 30 字上限。Python 按 Unicode 码点计数，包含标点，跳过空白。超限一次扣 30 分，最低为 0 分。Executor 在重写时获得上一稿和具体意见；三稿都未通过时，最终回复为 `None`。

用户用《》点名单个项目询问当前场地时，Critic 会在同一次模型调用中摘出草稿里的地点并标出证据序号。程序核对项目全名、用户给出的当前场地和草稿原文。串用相似项目、沿用旧地点、在没有证据时猜地点，最终分数最高为 79。证据不足时，简短请用户确认可以通过内容与字数审查。[六份固定草稿及证据](tests/results/venue-grounding-before.json) · [真实模型复测](tests/results/venue-grounding-after.json)

## 验证

```shell
python -m unittest discover -s tests -v
python tests/verify_live_chat.py
python tests/probe_named_revisit.py
python tests/probe_venue_grounding.py --check
```

第一条命令运行离线回归。其余命令需要配置模型服务。第二条验证跨会话称呼记忆，第三条展示更正场地后的空历史复问。第四条用六份固定草稿检查 Critic 的评分、实际路由及最终回复，任何一例与预期不符都会以非零状态退出。

运行 `python tests/probe_memory_evidence.py` 可用真实模型和空 SQLite 库重放《星桥》长问句。脚本记录模型提出的记忆、各节点输出、两张事实表的行数和轮次回执。Memory 会逐条跳过缺少用户原文支持的新事实，同批有依据的事实仍可提交。[修复前后实测记录](tests/results/memory-evidence.json)

本示例按仓库的 MIT 许可证发布。
