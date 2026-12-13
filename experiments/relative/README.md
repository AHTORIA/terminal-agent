# R17　当日好坏与相对偏好的可识别性

[数学假说](../../research/R17.md)。输入和指标同 [R16](../feedback/README.md)，均为数值合成，另有独立作者编写的偏差数据 [R17X](../../research/R17X.md)。先读昨日记录，预测两个支持方式，再看到今天的操作、响应和潜在链接。真实偏好和场景代号不交给算法。所有策略在两套独立作者的开发集及原始开发集上比较。bias-dev 中选择最强的外部统计方法 r17x_gls，所有测试固定。G 为 R16 联合归因。H 对日内正反应数量作条件化。half 固定一半概率由不依赖偏好的均匀计数模型生成当日总量，mix 对 G、half、H 的完整规范化似然在线更新权重。混合率长期不变的假设、共同策略先验、似然强度与归因图均可能错误。

**预定三个正式比较。** 配对方法、换号检验和分母同 R16。每项必要检验的 p 门槛为 .05/3。提前区分以未见情形 bias-ood 为主的偏差问题和以 R16 的 test、ood 为主的普通泛化问题。每个条件都须满足，不能用平均分掩盖不同组的明显损失。

1. H1 在 bias-ood 中，H 对 G 及简单中心化 centered 的 match 至少各高 1 个百分点，且两组 p 都过线。
2. H2 在 bias-ood 中 mix 比 G 高 2 个百分点以上且 p 过线，另两个普通面板各自的 95% 区间下界必须高于 −1 个百分点。若只过前一条件，仅报告有条件改善。能否与强基线竞争另以 mix 对 r17x_gls 的三个区间和点差判断，不用早先被击败的基线宣称领先。
3. H3 在 bias-ood 中，mix 和 H 相对各自的 independent 均至少提高 1 个百分点、p 同时过线。若只在少数条件好，不能说联合归因是一般性贡献。
4. 另报告全体消融和按用户层的误差。开发期看过的 mix_separate 等不得事后取代主方法。e 量的主张仅限严格条件可交换的零假设。null.py 以固定四动作穷举所有符号组合，并在 4,000 条模拟轨迹（四组各 1,000 条）上检验反例。固定位置偏差不满足零假设。不得用可交换性拒绝率估计现实策略正确概率。

## 运行

在仓库根，用 Python 3.12、NumPy 2.5.5，与 R16 共用环境。所有正式轨迹先冻结 `results/r17/stable.json` 的规范 LF 哈希。每一组使用新的仓库外目录，先保存逐人预测再读取目标，不在历史中追加探针或答案。数值文件无原始用户内容。

初次冻结的 freeze.json 仅供追溯。长序列下溢修正后在读取未见数据前重新锁定 stable.json，复验请用新文件。七个开发与验证面板的行为选择保持一致。

~~~powershell
$w = '../../work/phase2'
$py = "$w/env/Scripts/python.exe"
$h = 'experiments/relative'
& $py -B "$h/test_protocol.py"
& $py -B "$h/null.py" --out "$w/runs/r17-null"
foreach ($p in @('dev','external','bias-dev')) {
    & $py -B "$h/run.py" --out "$w/runs/r17-$p" --split $p
}
& $py -B "$h/run.py" --out "$w/runs/r17-validation" --split validation --freeze results/r17/stable.json
# 只用于已批准的最终检验或事后复现
foreach ($p in @('test','ood','bias-ood')) {
    & $py -B "$h/run.py" --out "$w/runs/r17-$p" --split $p --freeze results/r17/stable.json --release
}
~~~
