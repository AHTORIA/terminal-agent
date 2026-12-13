# R14P 第三次开发试验与未完成任务恢复

## 把识别和读出分开

[登记意图](R14_V3_DEV_PLAN.md)是在同一条既有合成历史上检查两个问题。原动作对应的后续反馈能否归因到正确情境，记下来的策略又能否在选择时被用对。这里的 99 段历史和 33 个问题都来自同一开发人物。四个跨会话指标按同一题在选项顺序正反两次都正确来计数。

[第三版 A](../results/r14p/r14p-user_a-q4-v3-paired.md) 对反馈识别提供准则，读出用菜单。[第三版 C](../results/r14p/r14p-user_a-q4-v3c.md) 恢复 anchored 识别，把准则交给读者。模型、历史、处理上限、顺序和核心源码摘要一致，两个环节一起改变。不能将二者差解释为某个模块的独立因果效应。第二版改变了源码与引导长度上限，也不能补作严格的二乘二检验。

| 方法 | A 末测 /28 | C 末测 /28 | A 变化前后 /5 | C 变化前后 /5 |
|---|---:|---:|---:|---:|
| 无历史 | 7 | 9 | 0 | 0 |
| 事实 | 12 | 12 | 1 | 0 |
| 动态示例 | 21 | 16 | 0 | 1 |
| 最近反馈 | 21 | 21 | 2 | 1 |
| k_advice | 21 | 18 | 1 | 0 |
| k_commit | 16 | 15 | 1 | 0 |
| 日志最近行动 | 19 | 16 | 1 | 0 |

19 个可匹配方法里，C 的末测有 3 个提高、2 个持平、14 个降低，变化前后成对成功有 1 个提高、6 个持平、12 个降低。每种方法的跨情境成对成功均为 0/3。所有方法共享人物、问题和若干模型请求，不把这 19 个数当作 19 名独立被试。

C 的上次中断发生在预测阶段之后。[恢复的原始计数](../results/r14p/r14p-user_a-q4-v3c.json)经冻结计分程序验证，889 次不同 HTTP 请求均有完整用量，合计输入 619,525、输出 17,258 token，内部计时合计 450.866 秒。只补做计分，不把已有预测记为本轮新发出的请求。62 段符合信号入口要求、35 段未核实、2 段无持续请求。此处没有读留出人物的答案，也不用于变更[正式方案](PRE_RELEASE_R14.md)。

## 复核

在锁定 LangMem 环境，从仓库根目录执行。若复做原始生成，数据缓存仅含固定版本的 user_a。重新生成会产生不同计时和运行摘要，不应覆盖已有回执。

~~~powershell
python -I -B -X utf8 experiments/procedure_replay/table.py r14p-user_a-q4-v3c.json
$arms = 'none facts fewshot last k_advice_fast k_advice k_scope0 k_commit k_carry vote point delete batch log_last log_pa_lag log_majority ix_memrl_value ix_ievo_matrix ix_request'.Split(' ')
python -I -B -X utf8 experiments/procedure_replay/replay.py --actor user_a --root $data --out $run --server $server --model $q4 --observer anchored --reader criteria --guide-limit 6144 --budget native --output 1536 --arms @arms
python -I -B -X utf8 experiments/procedure_replay/score.py --actor user_a --root $data --run $run --out $report --arms @arms
~~~

## R28 的可重复入口

跨月普通聊天另走独立的 [R28 方案](R28_PROTOCOL.md)，与上表没有共同分母。冻结的真实模型试验选择三层全做。在一般 Windows 检出中自动转换换行可能改变图指纹。原运行目录中 model.py 和 statement_audit.py 是 CRLF，其他图文件是 LF。请用 [独立导出工具](../scripts/reconstruct_social.py) 从登记 Git 对象恢复到仓库外的新目录。该程序按字节复原两个文件，检查图、脚本、数据和计划摘要，不修改当前代码。首次导出的 47 个文件缺少三个离线夹具和开发汇总，补齐后的 50 个文件通过十项自测并生成同一个计划摘要。

~~~powershell
python -I -B -S scripts/reconstruct_social.py --out $copy
Set-Location $copy
python -I -B -X utf8 experiments/relationship_eval/selftest.py
~~~

若使用本地开发历史，导出时另给 --ref e9b7ab7。计划 SHA-256 为 381abe06b13af568e4ca04605006ed1525e87ce0524e7d25541cdd95d6d5a754。应使用原冻结目录执行读者，不修改协议或输入。
