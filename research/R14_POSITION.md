# R14P 第三轮　反馈选择是否在回答正确的问题

本机真实 Qwen3-4B 模型，公开合成 user_a 的同一 99 个会话和同一可见投影。两位独立评阅均来自同一模型族，未获取真人标注。先提交 [2bc6ad0 开发测量约定](R14_V3_DEV_PLAN.md)，再做两次物理提取。无隐藏测试人物、末测偏好标签或评价提示进入本次计算。每次提取 99 个请求，冻结读出与编辑设置，本页未使用下游答题。

| 观察 | 任务域同意 /92 | 正向命中 /38 | 负向命中 /19 | 正负平均召回 | 中性却被标正或负 /25 | 有符号精度 |
|---|---:|---:|---:|---:|---:|---:|
| [V2 标记反应](../results/r14p/feedback-anchored.json) | 53 | 24 | 5 | 44.74% | 14 | 29/51 |
| [V3 官方行为说明原序](../results/r14p/feedback-criteria.json) | 47 | 37 | 10 | 75.00% | 24 | 47/81 |
| [V3 官方行为说明逆序](../results/r14p/feedback-criteria_reverse.json) | 49 | 38 | 9 | 73.68% | 24 | 47/80 |
| [V3 符号相同时才用](../results/r14p/feedback-position.json) | 不合并 | 37 | 9 | 72.37% | 24 | 46/78 |

两个方向的平均召回均改善，领域预测均失败，故按约定保留 V2 作为后续主观察器。表中始终以两份评阅意见一致的 82 个动作计算符号精度和召回，其中 57 个有明确符号。域一致集为 92 个动作，二者不能混用。未覆盖项保留在召回的分母，不能计入预测为中性。A/B/C 不是目标名称。例如行为说明调换后，A 可能从“简短”变成“详细”，比较时先还原含义。

93 个动作中，两次实际选择语义相同 87 次，归一化的原始态度相同 88 次，出现同一字母却改变选项 3 次。仅交换位置没有消除中性误学，两次交集仍有 24 次。两次均给机器评阅为中性的 23 条动作同样错误的正向信号，给 1 条同样错误的负向信号。稳定重复不能替代校准。每次 98,515 输入 token，输出 6,412 和 6,501。请求时间总和分别 134.255 秒和 140.485 秒，交集的成本需要二者相加。

**解释的边界**　此次同时改变了任务说明、字段语义和公开选项解释。V2 与 V3 的差异只能归于整套修改。两份评阅并非真实态度。位置试验只考查 V3 内部的排列。没有控制设备非确定性，三次现象不全能归于位置。后续可以在相同模型与预算下测试将“有无对方法本身的评价”与“支持哪一个设置”分开，或独立校准不表态的风险。不能再用同一开发人的正负数据虚构确认效果。

## 复核

源代码 2bc6ad0，环境同[第二阶段](R14_STAGE_2.md)。运行两条独立的 replay.py，指定 --actor user_a --observer criteria 和 --observer criteria_reverse，二者共同设置 --arms extract --reader menu --budget native --guide-limit 6144 --output 1536。使用两个仓外新目录 $left 和 $right，$data 为只含开发数据的根。再在仓库根目录运行以下命令。尚无独立提取时不能直接核查输出摘要。

~~~powershell
python -I -B experiments/feedback_annotation/compare.py --root $data --run $left --out results/r14p/feedback-criteria.json
python -I -B experiments/feedback_annotation/compare.py --root $data --run $right --out results/r14p/feedback-criteria_reverse.json
python -I -B experiments/feedback_annotation/position.py --root $data --forward $left --reverse $right --out results/r14p/feedback-position.json
~~~

脚本拒绝覆盖不一致的历史结果。新推理运行请将输出路径换成新文件，因为时间戳和延迟不同。源记录存放于代码仓库之外的本地实验缓存，不将会话文本提交至仓库。
