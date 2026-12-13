# R23　选择记录与反应顺序

[结论和数学复核](../../research/R23_EXTERNAL.md) · [筛查记录](SCREENING.md) · [事前协议](PROTOCOL.md) · [冻结元数据](freeze.json) · [探索核验](FOLLOWUP.md) · [仅汇总结果](summary.json)

## 复现

从仓库根目录运行。实测 Windows x64、CPython 3.12.10、NumPy 2.5.5 和 PyArrow 26.0.1。只用 CPU，数值计算线程设为一。首次下载仅访问固定的公开开发文件。后两条不访问网络，不读取任何聊天档案，不执行上游代码。仓库还需保留[已锁定的 R18 开发读取器](../feedback_public/dev_source.py)。

~~~sh
python -I -B -X utf8 experiments/external_r23/run.py --fetch
python -I -B -X utf8 experiments/external_r23/run.py --verify
python -I -B -X utf8 experiments/external_r23/test_external.py
~~~

默认缓存为仓库上两级的 work/phase2/r23-ext。可在前两条命令中追加同一个 `--cache <仓库外的专用目录>`。若已保留 R18 六份开发文件，两条命令均可另加 `--tutor-cache ../../work/phase2/r18`。此目录只读，缺文件时停止，不自动补齐。没有下载完整数据仓库的入口。发现摘要不符时保留原缓存，换新目录重试。数据在本地按原条款保存，不得把缓存提交到研究库。

不带运行选项会输出聚合 JSON。首次归档用的 `--save` 以排他创建写入，拒绝覆盖原件。核验按 10 位小数和 LF 换行对比完整结果及源代码摘要。不同环境的线性代数、随机数库或代码调整可能改变结果，先检查版本和具体差异。不要用重新生成覆盖旧证据。

## 数据与变换

* A 取 Tae Soo Kim 等 [DiscoverLLM](https://arxiv.org/abs/2602.03429) 的 [SVG 训练表与许可](https://huggingface.co/datasets/kixlab/DiscoverLLM-multiturn-preferences/blob/c857bbf6265bdd573938eb7eac79a7a3131fa7ca/README.md)，作品和模拟候选均来自既有发布。对模型生成消息仅做长度、格式统计、逐字相等与前缀连接。原始 SVG 对象不下载、不渲染，不生成或重发回复。作者给生成对话和评分的许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，不能扩展至上游图形素材。
* B 取 Romain Puech、Georgy Salakhutdinov 和 Dimitris Bertsimas 的 [TutorDuel](https://arxiv.org/html/2610.17203v1#S4) [两份开发数表](https://huggingface.co/datasets/romainpuech/tutorduel/blob/c2a20c70c52c8df6c5dbe462d5ae3e6e08f9fec4/README.md)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。只从原选择概率计算固定配对三段损失，引入题序和依赖性干预。未使用发布的测试组、答复、拟合效用或人评。

[获取与校验](sources.py) → [候选审计](candidate.py) 和 [题序积分](order.py) → [连接核对](audit.py) 和 [有限总体证明复核](null_check.py) → [聚合及一致性检查](run.py)。单独运行 `python -B -X utf8 experiments/external_r23/null_check.py` 不需要数据。该辅助模块直接导入同目录的 sources，因此单独执行时不加隔离参数。上面的 run.py 和 test_external.py 都已处理隔离环境的路径。
