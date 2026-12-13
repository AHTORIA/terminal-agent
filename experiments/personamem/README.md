# PersonaMem　偏好变化、检索与答案捷径

两条互相独立的实验。PM1 使用 [PersonaMem-v1 32k](https://huggingface.co/datasets/bowen-upenn/PersonaMem-v1/tree/a8076d5608c93ba2a28983cd78aa99b01a163ae7) 发布的全部 589 道选择题，比较同一阅读器换检索条件的效果。PM2 使用 [PersonaMem-v2 文本测试](https://huggingface.co/datasets/bowen-upenn/PersonaMem-v2/tree/ed956dea41521fc4499acbc63f966e0fd3c053ba)的模拟会话作为检索和撤回控制探针。二者题集、任务、版本和评价不同，不能混合排名。对应的 [人物动态变化论文](https://arxiv.org/abs/2504.14225v2) 与 [隐式偏好论文](https://arxiv.org/abs/2512.06688v1) 均为 Jiang 等。上游数据卡许可分别为 MIT 与 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。修改包括历史裁切、仅用户句检索、分组、局部模型阅读与匿名统计，原始历史、问题和答案都不入仓库。

## PM1 的方法与观察

[锁定规则](PROTOCOL.md) · [非生成诊断](DIAGNOSTICS.md) · [补充分析的时间和限制](SENSITIVITY.md)。使用 Qwen2.5-1.5B-Instruct（q15）和 Qwen3-4B-Instruct-2507（q4）的本地 GGUF。两者同系列、训练与规模皆不同。每次读取都暴露题面和四选项，检索器只见当前问句和可见用户原话。模型、llama-server、问题集、适配器、候选计划和日志摘要均在对应结果的配置与指纹字段中。两份结果都逐行匹配 1,767 个提示内容摘要，未出现传输失败、无效选项或缺失 token 计数。这个设定使用受限输出语法，不能估计自然开放式回应的格式失败率。

| 阅读器 | 不读历史 | BM25 取五条 | BGE 取五条 | BGE 减 BM25，百分点 | BGE 减无历史，百分点 |
|---|---:|---:|---:|---|---|
| [q15](../../results/personamem/q15.json) | 199（33.79%） | 217（36.84%） | 232（39.39%） | +2.55 [0.00, 5.27] | +5.60 [2.37, 9.24] |
| [q4](../../results/personamem/q4.json) | 241（40.92%） | 320（54.33%） | 329（55.86%） | +1.53 [−1.00, 4.24] | +14.94 [10.51, 19.07] |

均以 589 题为分母，人物聚类自助法 10,000 轮，固定种子 1729。预置主比较要求超过 3 个百分点且下界大于零，**两个模型均未通过**。相对于无历史，BGE 在 q15 多答对60题同时丢失27题，在 q4 多答对122题同时丢失34题。答案提升与错误引入同时存在。q4 的 BGE 正确率在解释先前偏好变化原因时为 81/99，提出新想法时只有 20/93，不可直接推断产品理解了每类个性化任务。

| 模型 | 条件 | 全部输入 token | 请求时间中位数 / p95，毫秒 |
|---|---|---:|---:|
| q15 | 无历史 | 258,267 | 192 / 282 |
| q15 | BM25 | 650,359 | 290 / 371 |
| q15 | BGE | 644,537 | 288 / 370 |
| q4 | 无历史 | 258,267 | 349 / 439 |
| q4 | BM25 | 650,359 | 557 / 677 |
| q4 | BGE | 644,537 | 555 / 679 |

时间为本机单请求端点耗时，未加候选准备、启动或正式对话的多轮检查成本。每一格有 4,712 个输出 token。时间和模型不能跨机器直接比较。候选计划生成有 2,590 次 ONNX 单条编码，未截断。BGE 与 BM25 仅两题提示文本完全相同，两个阅读器在这些题上内部均一致。

**为什么不能把选择题正确率当作记忆水平。** [16 个不做生成的控制](../../research/literature/personamem/nonreader.json)中，始终选最长的候选即可得 304/589（51.61%），规则连题目都不需要看。若让 BGE 的五条原话通过向量均值相似度直接选答案，得 289/589（49.07%）。[补充对照](../../results/personamem/sensitivity.json)表明 q15 的 BGE 相对最长项为 −12.22 个百分点 [−17.39, −7.29]，q4 为 +4.24 [−1.05, 9.60]。没有一个阅读器能据此稳胜长度捷径。最长项错误的 285 题中，q4 无历史和 BGE 分别答对 85 和 110 道。这是看过答案后的解释分组，不在预测时使用。原协议保留重复和困难题，未据此调参、删题或修改记分标准。

**历史截止点。** [作者入口第216–217行](https://github.com/bowen-upenn/PersonaMem/blob/d07e6ade22e85e0e5d562247323a9c3e07553226/inference_standalone_openai.py#L216-L217)按 `history[:end_index_in_shared_context]` 取前缀，不含右端。589 题都排除了共享历史中的后续消息。400 个前缀恰好以用户句结束，其中64个末句和当前问题完全相同。保留作者约定，不手动删除最后一条。正文相同的选项与正确选项同题出现17次，完全相同的输入有3个额外重复行。另有 6 行复用了相同问题和选项，不能因此假设历史也相同。四种预算内方法选中的五条裁切后没有重复原话。问题排序和重抽仍受20个人物的限制。

## 运行 PM1

从仓库根目录，用 Python 3.12 和[实验依赖](../requirements.txt)。下例为 PowerShell。首次联网仅为获取公开文件，缓存必须放在仓库外。已有数据时去掉 `pm_data.py` 的 `--download`，为 `fetch_encoders.py` 加上 `--offline`。准备与导出程序不覆盖既有文件，独立复跑需要新目录。读取已有计划可以直接执行 dry run。

```powershell
$d = "../local-eval/personamem"
$m = "../local-eval/encoders"
$p = "experiments/personamem"
python "$p/pm_data.py" --data $d --download
python experiments/fetch_encoders.py $m bge-small-en-v1.5
python "$p/prepare.py" --data $d --encoders $m --out "$d/plan.json"
python "$p/quiz.py" --data $d --plans "$d/plan.json" --dry-run
python "$p/diagnostics.py" --data $d --plans "$d/plan.json" --encoders $m --out "$d/nonreader.json"
python -m unittest discover -s $p -p "test_*.py" -v
```

若已有本地 llama-server 和两个本地 GGUF，按下例设置本地路径再运行。无远端回退。日志已存在且中途异常退出时仅给相同的 `quiz.py` 命令加入 `--resume`。已有失败会留在分母内。脚本没有自动重试失败的实验。资源不足时可以先给 quiz 指定 `--per-persona 1`，须另存，不能与全量结果混合。

```powershell
$server = "path/to/llama-server.exe"
$models = [ordered]@{q15="path/to/q15.gguf"; q4="path/to/q4.gguf"}
foreach ($name in $models.Keys) {
  python "$p/quiz.py" --data $d --plans "$d/plan.json" --server $server --model $models[$name] --out "$d/$name.jsonl" --methods none bm25 bge --mode choice
  if ($LASTEXITCODE -ne 0) { throw "Reader run incomplete" }
  python "$p/score.py" --data $d --plans "$d/plan.json" --run "$d/$name.jsonl" --out "$d/$name.json"
  if ($LASTEXITCODE -ne 0) { throw "Score validation failed" }
}
python "$p/sensitivity.py" --data $d --plans "$d/plan.json" --control "$d/nonreader.json" --q15 "$d/q15.json" --q4 "$d/q4.json" --out "$d/diagnostic.json"
```

若只想复核本仓库现成的匿名预测，无需本地生成器。准备数据和计划后，执行下列命令，核对聚合、分层和配对自助法。它不重放原始 HTTP 日志。

```powershell
python "$p/sensitivity.py" --data $d --plans "$d/plan.json" --control research/literature/personamem/nonreader.json --q15 results/personamem/q15.json --q4 results/personamem/q4.json --out "$d/checked.json"
```

## PM2 的独立入口

[分组、许可与盲法边界](PM2_SPLIT.md)。本版本使用 [v2 作者项目](https://github.com/bowen-upenn/PersonaMem-v2/blob/d29d91d016add354e459dfeb0d24af08bc402e2a/README.md)对应 HF 文本题库。档案树不止一个生成批次，不按文件修改时间或名称排序挑最后一个。采用每行的 `chat_history_32k_link`，同时核对目录清单 SHA-256、对应历史的 Git blob SHA-1、person 及消息数。这里只使用模拟文字，禁用系统提示、助手代答、题型、是否有答案或 gold 偏好作为特征。整段历史在问题之前，测试问题不会再写入。它与 v1 的逐行前缀切分不同。

```powershell
python "$p/pm2_data.py" --data $d --download
python "$p/pm2_plan.py" --data $d --encoders $m --out "$d/pm2-dev"
python "$p/pm2_plan.py" --data $d --encoders $m --out "$d/pm2-dev" --verify-only
python "$p/pm2_labels.py" --data $d
```

默认只投影开发人物。先冻结评测方案和方法参数，之后由负责人给这三个入口同时增加 `--split holdout --release-holdout`，改用新的导出目录。已完成的数值结果按人物原子写入，重跑同命令会校验配置和断点再续算，缓存冲突会中止。下载器核对每个历史文件，已下载文件无需重复抓取。程序化隔离依赖操作者遵守规则，原始 CSV 本身未加密。

- `pm2_data.iter_public(root)` 输出匿名键、问题、完整用户原句元组，只有后两者可进入策略。按原出现位置的零基索引，不合并重复。开发缓存 `scores.json` 和 `top5.json` 均为题键再按方法名查表。前者为全部用户句原序分数，后者按分数降序给出五个索引。BM25 与 BGE 无日期输入，英语 BGE 使用项目查询指令、单条编码、512 token、单位化 CLS 向量。RRF 偏移 60，平分并列按相应倒数名次的均值贡献，终排序平分取最近原句。
- 开发部分有 50 人、1,246 问和 5,753 条用户原话。历史与问句合计 6,999 次编码，零截断。排序阶段累计 184.12 秒，未计下载、首次加载和生成。开发 `scores.json` 的 SHA-256 为 `f91d129f21081121986cec9529e40c1c83b7f59e7869b49189e1ef2c69e1e2d2`。跨机器或编码器运行库版本的尾部数值可能不同。
- `pm2_labels.labels(root)` 只在预测冻结后使用，逐字找发布片段在本人用户原话中的连续位置。727 道个人正例全部唯一匹配，撤回类 270 题中268题唯一匹配两句、2题未找到。他人类137题有1题多解。敏感类112题未能按此方式唯一对齐，不能把缺失当安全成绩。撤回语句可能重述旧值，找到旧段落、重述了旧值、真正泄露以及落盘删除是四个不同层次。此投影不等于作者完整问答任务。
