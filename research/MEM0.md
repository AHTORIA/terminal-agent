# R05　写入方式对找回证据的影响

**在公开 LoCoMo 的十段对话上，Mem0 直接存原始轮次是强基线。** 以每段对话独立建立的库检索前十条，完整命中 849/1,536 题。相同原文表示和编码器上的 RRF 为 802/1,536。平均差值 3.06 个百分点，按整段对话重抽的 95% 区间为 [1.50, 5.24]。十段中九段较高，一段相同。按段等权的差为 2.87 个百分点。只有十个独立单位，不能把每道题当独立用户。

## 数据边界与比较条件

[论文](https://aclanthology.org/2024.acl-long.747/)、[固定公开版本](https://github.com/snap-research/locomo/blob/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/data/locomo10.json)、[实验登记](EXPERIMENT_REGISTRY.md)和[同口径 A-MEM 记录](AMEM.md)。LoCoMo 由生成和人工处理得到，按 CC BY-NC 4.0 用于非商业研究。这里只做**来源检索**，未使用作者 GPT 问答成绩。所有 1,986 个问题产生检索，其中 1,536 个类别 1–4 且有标注证据的问题计分，找不到来源的证据仍算未命中。没有调用收费服务或私人档案。

使用 [Mem0 OSS 2.2.1](https://pypi.org/project/mem0ai/2.2.1/) 的原始 Memory.add / Memory.search、内嵌 Qdrant、FastEmbed BM25 和 spaCy。安装的 wheel SHA-256 为 fe91bb91ac8926231993a4aa58df00a60c6c74c709e6a338fe399500776eef4d，三个关键 Python 源文件另逐个核验。未修改官方源码。向量后端统一为量化 BGE-small-en-v1.5，问题加检索前缀。写入材料含说话人、原文和已有图片文字说明。使用 user_id 隔离，外层逐对话重建临时库。一次取 10 条笔记，按触发写入的轮次去重，不回填。官方抽取能依赖先前对话，来源定位不代表完整事实归属。两组的原文对照排序经逐题核对完全一致。

## 前两段的配对诊断

以下用相同的 788 个历史轮次与全部 304 次查询，只对其中 231 题打分。开发阶段事先选用前两段，未按结果筛选。相同来源口径可对照具体配置，生成、检索及工具开销不同。

| 写入和检索配置 | 集齐证据题数 | 比例 | 生成调用 | 写入中位毫秒 | 检索中位毫秒 |
|---|---:|---:|---:|---:|---:|
| [Mem0 直接存原话](../results/r05-mem0-raw/summary.json) | 130 | 56.28% | 0 | 39.0 | 60.1 |
| [Mem0 官方抽取](../results/r05-mem0-extract/summary.json) | 91 | 39.39% | 788 | 5571.5 | 55.3 |
| 原文 BGE | 120 | 51.95% | 0 | 未单测 | 未单测 |
| 原文 BM25 | 105 | 45.45% | 0 | 未单测 | 未单测 |
| 原文 RRF | 126 | 54.55% | 0 | 未单测 | 未单测 |

实际生成器为本机 Qwen2.5-1.5B-Instruct Q4_K_M，温度 0、种子 1729、上下文 12,288、每次输出最多 1,000 token。共计输入 7,096,386，输出 449,010 token。两段记忆总处理时间约 4,181 秒，含独立检索对照。643 个轮次返回 1,172 条笔记，145 轮没有笔记。788 次 HTTP 均成功，95 次因长度停止，这 95 轮均未写入，另记录 9 次上游异常。不能把 HTTP 成功和抽取成功等同，也不能脱离具体模型和预算否定整个抽取方法。

[配对核查](../results/r05-mem0-extract/coverage.json)逐个问题沿来源索引查到以下差异。

* 同时命中 84，只有原话命中 46，只有抽取命中 7，均未命中 94。抽取带来一些新命中，丢失更多。
* 231 题中有 1 题证据无法在原档中定位。67 题至少一个正确来源没产生任何笔记，其中有 35 题被原话检索命中。其余 163 题的证据均有触发笔记，原话与抽取各命中 95 和 91。这是事后按写入成败划分，不能作为一般检索能力的无偏估计。
* 保留未触发长度终止的全部金来源题共 187 个，原话和抽取为 106 / 91。以抽取版本每题实际返回的唯一来源数截短原话版本，原话仍有 125/231。长度终止和重复来源都只能解释部分差异。这些敏感性分析不能替换主分母。
* 这支持一个可以继续检验的设计。授权范围内的原始来源和摘要可以分别参与检索。摘要有助于重述，来源可以在摘要遗漏或变形时复核。用户删除时必须同时使两者及相应向量失效。此处没有验证联合检索是否有额外收益。

## 复现

在仓库根使用 CPython 3.12。先为通用评测安装 [实验依赖](../experiments/requirements.txt)，另建 Mem0 环境。以下约定 $w 指向仓库外的实验目录。$server 和 $model15 由使用者指定同一版本的本地二进制和权重。数据和模型首次下载需联网，已有缓存添加 --offline 可以只校验。公开数据和原始请求不进入仓库。首次运行使用新目录。原始对照未启动模型，其运行与抽取实验间只更改了服务启动器显式指定 Windows 可执行路径的参数。两个端点代码指纹在核验中单列。

~~~powershell
$w = '../../work/phase2'
$py = "$w/env/Scripts/python.exe"
py -3.12 -m venv "$w/mem-env"
$mem = "$w/mem-env/Scripts/python.exe"
& $mem -m pip install -r experiments/requirements-mem0.txt
& $mem -m pip check
& $py experiments/fetch_public.py "$w/public" locomo
& $py experiments/fetch_encoders.py "$w/encoders" bge-small-en-v1.5
& $py experiments/mem0_cache.py "$w/mem0-bm25"
$data = "$w/public/locomo10.json"
$common = @('--data',$data,'--encoders',"$w/encoders",'--stopwords',"$w/mem0-bm25")
$raw = "$w/runs/r05-mem0-raw"
$infer = "$w/runs/r05-mem0-extract"
& $mem -I -B experiments/mem0_baseline.py @common --blocks 10 --out $raw
& $mem -I -B experiments/mem0_baseline.py @common --blocks 2 --infer --server $server --model $model15 --out $infer
& $py experiments/mem0_score.py --run $raw --data $data --out "$w/verify/raw.json"
& $py experiments/mem0_score.py --run $infer --data $data --out "$w/verify/infer.json"
& $py experiments/mem0_loss.py --data $data --raw $raw --extract $infer --out "$w/verify/overlap.json"
~~~

[适配器](../experiments/mem0_baseline.py)在启动时核对核心依赖与上游代码、禁遥测并阻止非回环出站。它没有将云平台接到模型，也没有用真实档案。若上次中途退出，保留 progress 和已完成的 block 统计。恢复时只复用完整对话，重建中断的对话会新增本机调用，应单列失效尝试。不同硬件和服务的时间及原始文件散列不具有可交换性，复验应比较分母、分块差异、关联来源数、错误分布与完整命中。
