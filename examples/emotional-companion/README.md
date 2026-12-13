# LangGraph 情感陪伴示例

## 长期陪伴研究版

Echo Studio 与本目录 CLI 现在共享带时间的版本记录、主题索引、支持偏好、记忆管理和意图限制。普通聊天会调用它们。网页可在侧栏创建自愿开启的档案，CLI 使用同一 SQLite 文件与用户 ID 重连。原 V4 的接口与工具仍保留，下一节介绍原始机制。

用 `/memory` 查看来源，`/forget 来源轮次` 忘记该轮，`/clear confirm` 清空，`/care off` 关闭聊天内关怀。显式删除会使旧回放缓存失效。可选 `--deep-audit` 每稿最多增加 12 次结构化调用，底层重试另计。主流程最多三稿，部署时留意成本。

可以直接在 Echo Studio 侧栏管理称呼、回复长短、陪伴方式和主动问候。终端输入 `/prefs` 查看生效顺序，`/pref support today listen` 设置今天先倾听。详见[偏好、有效期与撤回](../../docs/echo-preferences.md)。网页档案采用 SQLCipher，CLI 的普通 SQLite 数据文件仍为明文，二者不会自动互转。

[研究及验证](../../research_outputs/echo-continuity/reproduction_report.md) · [完整复现](../../research_outputs/echo-continuity/environment_report.md) · [档案隐私说明](../../docs/echo-profiles.md)

V4.0 使用五个 LangGraph 节点完成个人事实回忆、情感陪伴、模拟工具执行和后续对话中的关怀。终端可以查看 SQLite 证据来源、工具回执和各稿评分。

```mermaid
stateDiagram-v2
    [*] --> Planner
    Planner --> Memory
    Memory --> Proactive_Check
    Proactive_Check --> Executor
    Executor --> Critic
    Critic --> Executor: 低于 80 分且未满三稿
    Critic --> Delivered: 总分至少 80 且 Fact_Accuracy 为 10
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

## V4.0 防幻觉架构

- 个人事实回忆走摘录路径。Executor 从本用户的 SQLite 记录中选择能回答问题的序号和连续原文。没有可用记录、选择越界或摘录无法核对时，交付固定答复“抱歉，我目前没有相关记录”。模型的计划和旧助手回复没有证据资格。
- 普通草稿由 Critic 标注具体实体和证据序号。程序核对来源、原文、标题、时刻和工具执行凭据。事实维度 `Fact_Accuracy` 范围为 0–10，必须达到 10 且总分至少 80 才能发布。引用缺失会触发重写。自由文本中的语义和实体识别仍依赖模型。
- 审查前重新读取当前用户的事实和工具回执。发现来源不一致、同轮写入冲突或终端交付与审查矛盾时，终端只显示安全通用回复。

## V4.0 工具调用与主动关怀

| 接口 | 示例 | 可见效果 |
|---|---|---|
| `play_music(mood)` | 我明天考高数，好紧张，放首歌吧 | 本地 Mock 按心情选择音乐类型，写入 SQLite 回执，再生成共情回应 |
| `set_reminder(time, task)` | 请在08:00提醒我带准考证 | 核对用户给出的时间和事项，在 SQLite 创建模拟提醒 |

工具只对本轮匹配的明确请求开放。每个用户、轮次、工具只有一张回执，重试和重写复用结果。两个工具均为本地模拟，音频播放和系统通知需要另接实际服务。

`Proactive_Check` 在记忆提交后运行。明确且带日期的任务将原话、来源轮次和日期一起保存；“明天”以记录当天为基准。后续对话中可对今天或明天的任务发起一次关怀，只有通过审查的关怀才标记已送达。它在对话中触发，关闭 CLI 后没有后台推送。

配置模型后，运行 `python tests/probe_v4.py` 可以重放餐厅问答和考试关怀两个剧本。脚本为每段对话使用临时数据库，重启 CLI 后检查同一用户的关怀及模拟提醒。交互时加 `--trace` 可查看状态与回执，其中包含对话内容。[真实运行 Trace](tests/results/v4-live.txt)

## 记忆与审查

Memory 使用本轮用户原话作为新增事实的依据。每次查询先取当前用户已保存的长期长度偏好 `reply_length`。用户明确提到《项目名》或《作品名》时，已保存事实中的完整标题优先，其余位置按字段名和原文关键词排名，总计最多五条。本轮新增或更正的偏好只出现在提取结果中。记忆和轮次回执在同一 SQLite 事务内提交，相同用户重试同一轮会读回原结果。[长度偏好 A/B 记录](tests/results/reply-length-ab.json)

“《星桥》的会场改为月桂厅”这样的事实按用户、标题和属性保存。两个项目可各自拥有同名属性，读取时保留用户原话和来源轮次。该设计借鉴了 Agentic LongLive 在当前提示点名实体时提供其状态卡的做法。[论文 §2.3](https://arxiv.org/html/2611.34907v1#S2.SS3)

Critic 从本轮输入和已传入的记忆中识别长度要求，给出内容基础分。只有“简短”或“简单确认”而无具体数值时，本实现采用 30 字上限。Python 按 Unicode 码点计数，包含标点，跳过空白。超限一次扣 30 分，最低为 0 分。Executor 在重写时获得上一稿和具体意见；三稿都未通过时，最终回复为 `None`。

用户用《》点名单个项目询问当前场地时，Critic 会在同一次模型调用中摘出草稿里的地点并标出证据序号。程序核对项目全名、用户给出的当前场地和草稿原文。串用相似项目、沿用旧地点、在没有证据时猜地点，最终分数最高为 79。V4.0 对缺少证据的回忆问题统一使用固定答复。以下链接保留 V3 的对照结果。[六份固定草稿及证据](tests/results/venue-grounding-before.json) · [真实模型复测](tests/results/venue-grounding-after.json)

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
