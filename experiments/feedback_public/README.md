# R18 / TutorDuel　仅开发集的识别边界

[论文 `4](https://arxiv.org/html/2610.17203v1#S4) · [原始数据卡](https://huggingface.co/datasets/romainpuech/tutorduel/blob/c2a20c70c52c8df6c5dbe462d5ae3e6e08f9fec4/README.md) · [上游回放](https://github.com/RoGy-Labs/tutorduel-code/blob/main/persona_bench/replay.py) · [审计和结果](../../research/R18.md)

数据由 Romain Puech、Georgy Salakhutdinov 和 Dimitris Bertsimas 发布，许可 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。这里新增固定展示试验、选择预测损失和可识别性反例，只分享汇总，不复制原数据或上游代码。未使用作者的人工标注。纯模拟学生、合成教学问题。禁止用这里的数字声称识别出情绪、解决了模糊归因或获得官方分数。

## 开发协议

2026-12-13。先查看开发集的目录、数据卡、索引及题号，再写此协议，然后才读取选择概率。没有独立预注册或盲测。固定提交 `c2a20c70c52c8df6c5dbe462d5ae3e6e08f9fec4`。只读两个裁判 `v3.1L`、`v3.1J` 下 `types/dev/{P.npy,qids.npy,index.json}`。不得下载或访问 `test*`。开发内部的前后半区分历史与打分，不能充作官方独立测试。

1. 300 次到访，每次 24 道题。档案模板共 8 个，题号共 7200 个。仅在逐题对齐、题号全局不重复、两个裁判档案顺序一致时运行。同一模板的多次出现没有标识为同一人的连续会话。按 8 个固定模板等权汇总，同时保留每模板及到访等权结果。不把 54000 个评分格或随机种子当独立用户。
2. 每次到访前 12 题各展示一对。由 6 臂完全图去掉随机完美匹配，打乱 12 条边及左右次序。每个风格恰显示 4 次。只按 L 的 `P` 对每题抽一个二元结果，禁止用完整概率、档案、题意、裁判特征或拟合效用做预测。随机种子 100–131，NumPy PCG64。不同方法在同一种子下共用同一批展示与反应。种子编号沿用上游开发范围，展示方案和随机流单独定义。
3. 各到访第 13–24 题全部 15 种配对是评分目标，无再学习。两个裁判各 300×12×15 格。L→L 为主要描述，L→J 检查换裁判。两者共用题目、答复及档案，J 也不构成独立样本。以给定官方概率 `p` 的条件期望 Brier 损失 `p(1−q)²+(1−p)q²` 打分，越低越好。无需抽取评分噪声。上游任务按全程展示两臂的强遗憾计分，协议与其不同。
4. 固定比较。`coin` 猜 0.5。`own` 以每臂胜场加一、败场加一平滑，取两臂对数胜算之差再取 sigmoid。`pool` 在其余 299 次到访按配对统计加一平滑的直接胜率，提供强的非个性化基线。`blend` 固定等权混合 own、pool。`other` 用另一次到访的 own 代替本次，遍历 299 个等预算来源并平均损失。再按档案模板相同与不同分别统计 `same_type` 和 `other_type`，只做事后来源分析。这两项用到隐藏模板来挑选来源，不是可部署预测器。pool 和 blend 允许批量使用其他到访的前 12 题，没有时间先后假设。零信息和四种数据预算不可混报。
5. 比较 own 相对 other、pool、same_type 的损失变化和 blend 相对 pool 的变化，按模板呈现差异。给种子间极值描述回放随机性，不构造人群置信区间，也不设上线阈值。变量仅是观察到的相对选择，同一模板不等于相同真实个体。
6. 另用完全不依赖预测器的计算，展示对每个 `0<p<1` 都有两种不同的绝对正反应率，在条件二选一时却产生相同的 `p`。验证两裁判的全开发概率表，再以精确分数给单例。这个构造是非识别性的反例，不能把构造出的绝对反应拿来给 R17 打分。

## 复现

仓库根目录，Python 3.12 和 NumPy 2.5.5。在仓库之外设置新缓存目录。第一条只取指定的 6 个开发文件，后两条离线运行。缓存已存在且摘要不匹配时不会覆盖。输出是 JSON 汇总，不含题目或逐条判断。

```sh
python -B experiments/feedback_public/tutorduel.py --cache ../../work/phase2/r18 --fetch
python -B experiments/feedback_public/tutorduel.py --cache ../../work/phase2/r18 --check results/r18/dev.json
python -B -m unittest discover -s experiments/feedback_public -p "test_*.py"
```
