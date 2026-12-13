# ES-MemEval　询问、时间与拒答

**ESM1** 是公开模拟问答的受限检索评测。它使用 Tiantian Chen、Jiaqi Lu、Ying Shen、Lin Zhang 的 [ES-MemEval](https://doi.org/10.1145/3774904.3792143) 作者发布 [Zenodo v1.0.0](https://doi.org/10.5281/zenodo.18338564) 中的一部分。[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 下的改动包括去种子、去角色、按时间排序、分组与改用检索指标。版本及人物切分见 [SPLIT](SPLIT.md)，预先定义指标见 [SCORING](SCORING.md)。档案 SHA-256、JSON SHA-256、代码版本和分组摘要都锁在 [esm_data.py](esm_data.py)。这里没有发布对话。请将本地缓存放在不会提交到 Git 的目录。

## 如何运行

在仓库根目录使用 Python 3.12 和 [实验依赖](../requirements.txt)。示例为 PowerShell，首次下载由数据和编码器两条命令明确发起，仅访问公开静态文件。已有适配缓存和编码器时可去掉第一条命令的 `--download`，第二条增加 `--offline`。下列命令均只处理开发人物。

```powershell
$e = "experiments/esmemeval"
$d = "../local-eval/esmemeval"
$m = "../local-eval/encoders"
python "$e/esm_data.py" --data $d --download
python experiments/fetch_encoders.py $m bge-small-en-v1.5
python "$e/esm_plan.py" --data $d --encoders $m --out "$d/esm-dev"
python "$e/esm_plan.py" --data $d --encoders $m --out "$d/esm-dev" --verify-only
python "$e/esm_score.py" --data $d --plan "$d/esm-dev" --out "$d/dev.json"
python -m unittest discover -s $e -p "test_*.py" -v
```

`esm_plan.py` 按人物保存数值断点，连续运行同一命令会先核对配置、模型文件、用户投影、程序摘要和现有结果。只读复核不重复推理，也不读取权重。完整性核查针对本地重复运行，不提供防恶意篡改的签名。跨硬件复跑允许比较排序与计数，时延和末位浮点无需逐比特一致。独立检验时由负责人先记录冻结版本、评分合同和基线，再给三个程序全部加 `--split holdout --release-holdout`，缓存和输出更换到新的隔离目录。不要把开发和留出结果拼成一次盲测。

## 代码对应

- 作者的 [ChatRoomBuilder](https://github.com/slptongji/ES-MemEval/blob/692624208acc077b8867698c1d6fcd998dee641a/src/lib/shared/chat_rooms/chat_room_builder.py) 载入会话与消息索引，[MessageIndicator](https://github.com/slptongji/ES-MemEval/blob/692624208acc077b8867698c1d6fcd998dee641a/src/lib/shared/data_provider/message_indicator.py) 生成 `session:idx`。本适配器只投影可明确归属的模拟 seeker，保留同日原序。发布包 18 人中有 6 人至少出现一次原会话日期逆序，因此不将文件行号当真实日期。日期以发布者的天级时间为准。
- [上游检索代码](https://github.com/slptongji/ES-MemEval/blob/692624208acc077b8867698c1d6fcd998dee641a/src/lib/qa_retrieval/qa_retrieval_experiment.py) 以证据和文档索引相交定义正确候选，并提供跨用户采样。[上游回答代码](https://github.com/slptongji/ES-MemEval/blob/692624208acc077b8867698c1d6fcd998dee641a/src/lib/qa/qa_experiment.py) 包含 F1、BERTScore 和模型评判。本线不跨用户采样，不把有标签的候选提供给方法，且不读取参考回答或调用在线裁判。不能与论文表 3 的生成问答准确率直接比。
- `iter_public(root)` 逐个返回匿名键、问句、求助者原句元组、同长日期元组。匿名键由编排端用于关联输出，策略只见后三者。检索缓存 `scores.json` 和 `top5.json` 均为题键再到方法名，前者是从旧到新全长分数，后者是分数从高到低的 0 基索引。重复原话按出现位置计数。BM25 用项目的 1.2 和 0.75。量化 BGE-small-en-v1.5 的查询有英语指令前缀，单条编码，最大 512 token，首 token 向量单位化后取内积。RRF 偏移量 60，平分按倒数秩均值，最终同分优先较晚的发言。
- 替换策略时，`esm_score.evaluate(annotations, predictions, lengths)` 要求全量键严格相同，返回 0 至 5 个互异整数索引。先生成并冻结预测，最后由评分端单独读 `read_cache(root, "dev", "annotations")`。缓存只提供访问约定，不是系统级沙箱。

## 六人开发结果

[数值与核验摘要](../../research/literature/esmemeval/dev.json) 来自 6 名人物、107 段生成会话、1,202 条模拟求助者发言和 333 个问题。1,535 次 CPU ONNX 推理没有截断，按人物计时的检索计算共 24.384 秒，未包含首次加载、网络或用户回复生成。标签共有 67 条应拒答项，开发集这些项的证据列表都为空。上游全表存在带引文的拒答题，评分始终以作者的题型为准。

| 方法 | 证据完整可见 84 题 R@5 | 全部 266 非拒答 R@5 | 任一证据命中 | 全证据命中 | 最高分识别可答 AUC | 首两名差距 AUC |
|---|---:|---:|---:|---:|---:|---:|
| 最近 5 条 | 1.19% | 1.10% | 5 | 1 | 无 | 无 |
| BM25 | 19.06% | 15.76% | 96 | 7 | 0.518 | 0.472 |
| BGE | 30.41% | 20.95% | 125 | 17 | 0.629 | 0.455 |
| RRF | 29.74% | 20.37% | 115 | 16 | 0.447 | 0.512 |

另有 174 题部分可见，8 题无可见求助者证据。不可达标识按每题内去重累计为事件 170、种子 34、支持者 30、未知格式 6、不能定位轮次 1。包含全部不可达项并固定五条时，召回理论上限仅 70.78%。全量和完整可见两列的分母及问题难度不同。四个固定 top-5 基线在 67 个拒答项上都给了候选，不能用 AUC 充当已经实现的精准拒答率。BGE 命中至少一条的题数比全部命中多 108 题，仍缺乏支持完整判断的证据。最高分有一定区分度，排名差距在开发人群里没有可靠信号。小样本、合成来源和参考证据不完备都限制外推。
