# 长期证据检索的固定评测协议

首轮冻结 dev 和 holdout。后续增加第三组 stress，共 5 名新人物、43 轮、25 问。三组使用相同评分器。可在根目录运行 `python examples/emotional-companion/trials/suite.py --split all --out work/replay-01` 比较基线、完整版本和消融。每套首次查看后的分数按复测报告。详见[研究报告](../../../../research_outputs/echo-continuity/reproduction_report.md)。

复现命令从仓库根目录执行。先将原始 c460743 独立检出，例如解压该提交的 git archive 至同级 baseline 目录。传入 --source 时脚本严格校验模块加载位置。只需本仓库依赖，无需网络或模型。

```sh
python examples/emotional-companion/benchmarks/memory/replay.py --source ../baseline --split dev --scale 32 256 --output work/base-dev.json
python examples/emotional-companion/benchmarks/memory/replay.py --split dev --scale 32 256 --output work/full-dev.json
python examples/emotional-companion/benchmarks/memory/replay.py --split dev --ablate history --output work/drop-history.json
python examples/emotional-companion/benchmarks/memory/audit.py work/base-dev.json work/full-dev.json work/drop-history.json
```

消融分别用 history、links、scope，各关闭一个机制。默认不消融。先在 dev 验证，版本固定后再换为 holdout。两个 split 各有 6 名独立合成用户，每人 7 至 9 轮。场景、字段、原话、用户均不重叠，任务分布相近。留出集考查同类任务新表达和新主题的泛化，不测全新任务。PSV 中天数以 2026 年 1 月 1 日为第零天。事实行依次是相对天数、人物、抽取键、原话、可选候选摘录。问题行的第 3 栏是 ?类别，第 5 栏为预设检索词，第 6 栏为全部必要证据的来源天数，第 7 栏为特别标注的不应返回的来源天数。测试中包含假设句被错误抽取的负例。日期只通过 today 注入，轮次 ID 使用摘要。

所有人物共用一个临时库，按人物各自的时间顺序回放，无跨轮内存和聊天历史。每轮新建状态并调用生产 process_memory_turn，问题轮接着执行 recall_records。在结构化抽取边界固定模型返回，只向该步骤提供候选及检索词。与标注的比较在调用之后完成。未测模型抽取、答案选择、最终回复或真人获益，不将多余证据直接等同于对话幻觉。

## 固定指标

- 主指标 exact_all 要求整个可见证据集与必要集合相同，不增不减、不重复。逐条精确比较来源轮次和原话。多时点问题需全覆盖，顺序不计。按 recall、update、temporal、emotion、unknown 分组。时间题衡量时态选证，不单独评日期计算。
- all_required_at_5 为可答问题的完整召回，允许前五条中含其他候选。first_correct 为单一答案可答题的首位命中。unknown_nonempty 越低越好，表示无答案时仍有证据。forbidden_on_answerable 仅在标有特定错误来源的可答题中统计误召回。cross_user_or_bad_source 统计混入他人或无对应事实轮次的回答。每对数字是计数和分母。
- 默认独立建库 3 次并校验输出稳定。记录每轮 perf_counter 延时，包括首次建表、读写回执和证据检索，不含导入、模型推理、作答和评分。p95 用最近秩。额外重跑一次 tracemalloc，峰值仅指 Python 分配，含预测结果，不含 SQLite 本地堆和模型。database_bytes 包括关闭连接后库目录中的所有文件。--scale N 从零写入 N 个标题再查 10 个，计读写延时，规模探针不并入主分。
- 预先以 exact_all 多答对至少两题、无串用户为改善信号，同时披露各组退步、成本和全部错误。样本小且同一人内多题相关，结果是描述性观察，不代表统计显著性。测试数据完全合成，无真实用户材料。

`audit.py` 单独校验数据指纹和分割独立性。传入结果文件时，用原始返回的来源 ID 和逐字证据重算分数，并列出后续各版相对第一份结果逐题得失和每人净变化。每次请只比较同一 split。
