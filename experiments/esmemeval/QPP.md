# ESM1-Q　分数分布能识别什么

本补充诊断在 2026-12-13 09:43 北京时间制定，已知 ESM1 开发集 MaxScore 和首两名差的可答 AUC。固定 dev 6 人、三种检索器及其完整原始向量，不改主评测、样本、标签、阈值或已发表缓存。

参考 [Holdcroft、Abdallah、Jatowt，EMNLP 2026，§3.3 和 §4](https://aclanthology.org/2026.emnlp-main.517/)，并核对[作者评估器 c434394](https://github.com/JamieHoldcroft/the-magnitude-mirage/blob/c4343947bf80498f8aed7b25764c5081e6804c07/src/evaluate_qpp.py)。按公式重写，不运行外部源码。沿用 ESM1 的 k=5。取同五条的降序分数 $s_1,\ldots,s_5$。信号如下。

- MaxScore 为首位分数。Score Gap 为 $s_1-s_5$，另保留 ESM1 既有的 $s_1-s_2$。
- TopKStd 用总体标准差 $\sigma$，分母 5。LSMV 等于 $s_1\sigma$。NQC 等于 $\sigma / \mathrm{mean}(|s_i|)$，分母为零按作者代码置零。
- 作者实现的 MaxIterativeVariance 是所有前缀长度 2 到 5 的方差最大值，论文列最大标准差。二者在非负有限数下单调等价，保留两者做 AUC 对照。

两个主要诊断都放入全部问题。**检索命中**取前五与可见证据有非空交集，这是最接近作者 Success@k 的目标。**可答**取用户题型非 abstention，固定于上游标签，不能用前者代替。附加报告仅在非拒答题内区分检索命中，和仅在完全可见的非拒答题内区分证据是否找齐。均以较大值为正方向，不按标签反转。报告总体和人物内 AUC，正负平分各取一半。主要对照为 BGE 的 LSMV / Gap@5 对 MaxScore 的配对差。在同一组人物上按人有放回重抽人数等量的 10,000 轮（种子 1729），重新计算含人物间配对的总体 AUC 差，报告百分位区间与无效轮数。6 人重抽和多方法比较只作开发集解释，不声称独立泛化。
