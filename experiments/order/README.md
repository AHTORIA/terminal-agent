# R19　不把固定说话顺序当成偏好

[推导](../../research/R19.md)与[前一轮](../relative/README.md)。全部输入为数值合成日志。每人每天先预测两个情境中应采用的倾听或先问问题，再观察历史动作及带有候选指向的反馈。发生顺序为剩余可归因反馈的自然次序。禁止评测人群或未来反馈进入预测。严守这一顺序仍不能使反馈成为随机分配。行为改变可能影响将来的反馈，本回放没有估计这种因果效应。

## 在检验前冻结的判据

1. J1 是机制诊断。无策略偏好且位置偏差固定的自编反例中，J 的 e 过程应为常数，不得越过 20。改变动作布局且偏好真实存在的 strong 组中，则要求 60 天内至少半数越过。弱效应和布局不变的真偏好给出灵敏度和可识别性边界。独立作者的 null 组只报跨线人数、动作变化、出现强方向的比例，禁止给无真值的输入算命中率。若位置倾向随天变化、行动依赖早先反馈等，均匀条件排列假设可能失效，超过 5% 必须报告并分析。不能以空响应降低分母。
2. J2 的主要未见组为 order-ood。pair 对 mix、独立统计 r17x_gls 和 order-dev 事先选中的 r19x_twoway 三者在逐日选择 match 上均须至少高 1 个百分点，且各自双侧配对换号 p < .05/3。test、ood、bias-ood 三个迁移面板对 mix 的配对 95% 区间下界另须分别高于 −1 个百分点，才支持跨组改善。仅比某个对照好，或损失未被排除时，必须收窄结论。
3. J3 为归因机制独立贡献的严格检验。在 order-ood 中，pair 和 J 均须分别比保留中性边际的独立分配版本高至少 1 个百分点，且 p 各低于 .05/3。G 和 H 对应差值亦须披露。不能用均值或一个单独正例代替。其他间隔、强度与分层分析探索性报告。

所有比较按人整组配对重抽 10,000 次，种子 1729。区间为百分位区间，分母为零时省去该次并计数。换号检验采用 10,000 次整人交换下的加一校正，仅在两个方法用户级分母相同且零假设下轨迹差值符号可交换时有相应含义。程序保留全部用户分数及分母。没有针对同一人的每一天做独立抽样，场景的配比是设计者选择，不能据此推断自然人群的平均效果。越界检验和 match 是不同问题。

## 组别

* G、H、mix 与 R17 的逐日算法相同。pair_G、pair_H、J 是成对估计的三个端点，pair 为所有九个成对模型的联合预测。pair_fixed 关闭位置频率学习。slot_only 只把位置改用外生模型。local 不共享两情境。ind 去掉来源竞争。matched 先按无信息图重算每条链接被选中的概率，再独立分配，见[复核](../../research/R16_REVIEW.md)。它隔离了竞争导致的单边权重修正。
* 证据指标与选择分开。每对之前冻结赌注。至少一次跨越 20 的人数为 j_crossed 与 h_crossed。mean_variable 为边际允许多个排列的会话对数均值。mean_informative 要求实际观测的条件概率在候选状态中极差超过 1e-12。强方向另定义为后验中心化置信度绝对值至少 0.8 或独立统计方法的输出绝对值至少 2。这两个量没有统一校准，不能作胜负排名。
* 真值已知的分组按 R16 计分。主比较仅用整轨迹 match。开发选择仅用 order-dev 中外部 r19x_ 开头的方法。外部分组名称为 order-dev、order-ood、null。其余组与前两轮共用以避免改变诊断难度。power.py 的五组各 1,000 人 60 天是机制演示，事先已检查过 R17 的对应固定次序反例，不是独立留出。

## 复验

Python 3.12 和 numpy 2.5.5。规范 LF 源码哈希含全部预测器和生成器。原始数据保留在仓库外。使用新的输出目录。

~~~powershell
$w = '../../work/phase2'
$py = "$w/env/Scripts/python.exe"
$h = 'experiments/order'
& $py -B "$h/test_protocol.py"
& $py -B "$h/power.py" --out "$w/runs/r19-power"
foreach ($p in @('dev','external','bias-dev','order-dev')) {
    & $py -B "$h/benchmark.py" --out "$w/runs/r19-$p" --split $p
}
& $py -B "$h/benchmark.py" --out "$w/runs/r19-validation" --split validation --freeze results/r19/freeze.json
foreach ($p in @('test','ood','bias-ood','order-ood','null')) {
    & $py -B "$h/benchmark.py" --out "$w/runs/r19-$p" --split $p --freeze results/r19/freeze.json --release
}
~~~
