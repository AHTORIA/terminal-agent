# 无需模型或下载即可复核 G / H / J

[决策与失败分析](../../research/GHJ_RESULTS.md) · [事前联合登记](../../research/PRE_RELEASE_GHJ.md)。仅数值模拟。没有真实用户数据、模拟文本、研究用敏感档案或语言模型评分。

在仓库根用 Python 3.12 和 numpy 2.5.5。四个脚本的参数相互独立。公开分支已经包含十个面板的逐人预测。第一次完整复核大约需要几分钟，取决于 CPU。

~~~powershell
$py = '../../work/phase2/env/Scripts/python.exe'
& $py -B experiments/ghj/test_audit.py
& $py -B experiments/ghj/recount.py --release
& $py -B experiments/ghj/direction.py --release
& $py -B experiments/ghj/claims.py
~~~

1. 测试只读开发数据。recount.py 默认不运行语言模型或预测器。它逐面板再生成真值和可见日志，恢复所有选择，要求逐人预测的规范化联合哈希相符。统计正确数、改动数、恢复延迟等分子和分母，重新抽样，核对主要比较中 match 和 harm_per_day 的原始区间与换号 p 值，并给出分层区间。按场景固定人数，用户为配对单位。复核全部面板需要 --release。只验开发可用 --splits dev external bias-dev order-dev validation。
2. direction.py 重跑 G / H / J 主估计器和独立作者的定位对照，检查逐人选择与发布的预测一致。每个非空标签组分别列改变当天和此后 1 至 7 天的命中与分母，遇新变动立即归入新窗口。该曲线有截尾，区别于 R16 要求连续 7 天稳定真值的主延迟。稳定日是相邻两个真值相同的日子。zero_information 仅针对独立线性对照的残余信息。方向占用阈值对中心化后验为 0.8、0.9，对外部统计量为 2、3。entered 是从无方向到有方向，exited 为反向变化，direct 为相邻两天均有方向但方向相反。reversed 忽略中间空白比较有方向的天，repeated_reversal 以人物与情境为单位计至少两次反转。ever 以人为单位。强方向是数值诊断，没有对应自动持久写权限。零假设组不计命中。
3. claims.py 核对固定顺序和检出力实验的计数，按原登记同时检验每个必要条件，并以 0.05/9 重做敏感性。它复用已审核的统计结果，应先跑前两项。
4. 如需从推断开始，分别按 [R16](../feedback/README.md)、[R17](../relative/README.md)、[R19](../order/README.md) 在外部目录执行各组。R16/17 的最终目录在面板名后追加 -stable。R19 的 dev、external、bias-dev、order-dev 追加 -locked，其他保持原名。使用 --runs 指向其共同上一级并用 --results 指定一个新的导出目录。此时会额外比对执行前哈希与冻结记录、原始记分日志、逐人分数、所有场景汇总。将 power.py 和 null.py 生成的 r19-power 和 r17-null 两个目录放在新结果目录内，随后三条命令使用相同 --results。只有重新推断才能独立验证预测器产生这些决策。单独复算最终统计不能排除最初生成过程有错。

## 存储

每个面板的 choices.json 含原始预测摘要和按原顺序排列的记录。每条记录为 [序列字典, 下标数组]。按 rounds 顺序连接每轮的 methods，对第 i 个方法取下标数组第 i 个数作为字典位置。每个字符是一天的两项二值选择，第一项乘 2 后加第二项。空标签面板同样保留全部预测，只发布活动和证据计数。各轮共享的算法必须有完全相同的预测。单独的同名 JSON 为复算表。十组人群总量按轨迹计，不把多个方法或重放轮次当新样本。原始回执在本机研究目录另存。协议里的旧源码摘要用于追溯，复算采用 stable.json 和 R19 freeze.json。
