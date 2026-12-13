# R26　用户什么时候说、事情何时发生、计划是否兑现

2026 年 12 月 14 日，北京时间。普通聊天路径使用真实的 LangGraph、SQLite、CLI 和 Streamlit AppTest。人物、消息、档案和时间全部模拟，模型由本地脚本替代，网络请求被禁用。本文报告针对已知反例的工程回归。无法从这些结果估算真实用户的出错率、情感支持质量或长期受益。

## 同一组反例上的阶段对照

[原问题与检查定义](R26_CHALLENGE.md) · [修前记录](../experiments/live_challenge2/baseline.json) · [修后记录](../results/r26/repaired.json) · [检查程序](../experiments/live_challenge2/run.py) · [额外回归](../examples/emotional-companion/tests/test_time_integrity.py)

38 段合成历史共 65 项判断。每段历史可产生多项高度相关的判断。前后记录中各项的预期、探针摘要、模型设置和网页覆盖均相同。下表计的是未达到预期的项数。

| 范围 | 项数 | 修前 02addf8 | 已修隐私和授权 43f481c | 本次交付 |
|---|---:|---:|---:|---:|
| 下一条消息的隐私、策略授权、逐字回复 | 15 | 7 | 0 | 0 |
| 历史更正、日期合法性、事件与陈述排序 | 21 | 12 | 12 | 0 |
| 跨年面试、跨闰日答辩 | 12 | 8 | 8 | 0 |
| 旧档案隔离、撤回、多日待办 | 14 | 8 | 8 | 0 |
| 更正目标模糊、历史更正后删除当前 | 3 | 1 | 1 | 0 |
| 全部 | 65 | 36 | 29 | 0 |

11 个有明确更正目标的检查全部找到正确来源，包括允许拒绝的难例。只说“几天前”且有两个可能来源时，程序返回冲突，旧历史和当前投影都没有变化。修前符合预期的 29 项没有退步。阶段比较只能说明这些改动合在一起消除了已知失败，不能分摊到某条规则或估算独立泛化收益。

## 普通聊天如何处理证据

- [时间解析](../examples/emotional-companion/core/time_scope.py)在解析副本中处理数字、空格、相对天数、月、周、闰年及区间。原文保持原样。缺失日期、无效日期、单点和区间走不同分支。没有指定年份时通常取最近一次，紧邻日期的明确未来计划词可指向下一次。对“3 月 10 号至 11 号”可按同月查询区间，不能取首日删除旧来源。
- [事件记录](../examples/emotional-companion/core/timeline.py)区分 event_on 与 recorded_on。指定陈述日的更正先找对应发言，保留原事件日，在更正当天记录新原文。多条候选、明确指向某次发言却无法定位、跨句范围不清等情况返回冲突。只给月份的补述不会替换同月已知到日的事实。检索先过滤时间范围，再按时间轴和序数选取。区间内的第二次与全部发言分开处理。
- [检索与写入](../examples/emotional-companion/core/memory.py)按任务键读取各自到期日，同一句“明天和后天”可以对应两个事件。去除引文末尾标点造成的重复抽取，减少普通事实绕开任务到期和取消的情况。支持偏好按用户原文出现顺序处理，复查同轮撤销后的最终状态。相关改动涵盖支持规则，不能将整轮提升全归给日期解析。
- 对有明确日期的普通事实与情绪，如果事件日晚于发言日，保存为非当前证据。旧表沿用 history 状态，指这是一份已说过的计划。即使目标日期已过，也不自动推定事情已经发生。[答复](../examples/emotional-companion/core/grounding.py)在选择未来计划时保留可用的完整引文，降低摘出单独地名后误报为现实的风险。[审查提示](../examples/emotional-companion/core/graph.py)分别标明两种日期。
- [旧档案修复](../examples/emotional-companion/core/time_repair.py)在首次普通请求查询重试缓存之前按账户处理。合法待办按已有到期日校正。非法日原文保留为 invalid_date 供本人管理和删除，撤去主题索引与对应当前事实。旧版误升为当前的未来计划保留在可查询历史中。只有实际排除了错误当前投影、没有撤回或修订迹象、候选有效且来源写入回执匹配等情况下，才恢复可核验的普通事实。没有当前值本身不触发恢复。发生修复会使该用户旧回执和未完成请求失效，已有对话上下文时需重新开始该轮。部署前应在受控副本验证迁移，旧回执失效后无法靠切换代码恢复它们。

## 继续找反例

接续工作时的未提交版本已经能通过这 65 项。第一轮再加的 8 个测试方法均触发过至少一个失败。错误包括把“我说错了，我 3 月 5 日的住址……”匹配到 3 月 5 日说出的另一次发言，把“10 号至 11 号”当成单日，以及让明天的搬家计划提前替换今天住址。初步改动后又发现“我 3 月 10 日说过的搬家计划”可能因句末的“计划”被解释为明年。现在只用直接限定日期的未来词选择年份。

最终日期专项有 30 个测试方法，包含 15,360 个固定公历格式断言。采用 8 个年份、12 个月、1 至 32 日和 5 种写法，检查非法日期与 1900、2000、2100 等特殊年份。预期由 Python 的 date 生成，主要检验字符串解析与标准库的一致性。所有这些输入都属于开发回归。

一个八轮测试每次从空聊天历史进入实际对话图，只共享同一临时数据库。2 月 5 日补说 1 月 20 日住柳园，次日补说 1 月 5 日住竹山。问一月经历，先竹山后柳园，问二月两次发言，先柳园后竹山。2 月 10 日说次日打算搬到翠屏路，问当前地址仍得到柳园。2 月 12 日问昨天实际住在哪里，程序报告没有记录。问前天说过的搬家计划，可以找到有“打算”的原文。测试还核对了传入选择器和审查器的证据。

## 复验

本次环境为 Windows、CPython 3.12.10、SQLite 3.49.1、Streamlit 1.52.2、LangGraph 1.2.25、langchain-core 1.9.4 和 Pydantic 2.14.4。使用已安装仓库与陪伴模块依赖的 Python 环境，在本阶段源码根目录执行。修后完整探针连续跑了两次，全部输入摘要和逐项观测都匹配。R25 的 44 项也通过，仓库入口 81 项、陪伴模块 224 项测试全部通过。日期专项已包含在陪伴模块中，各组有覆盖重叠。

~~~powershell
python -I -B -X utf8 experiments/live_challenge2/run.py --strict --match results/r26/repaired.json
python -I -B -X utf8 experiments/live_review/run.py --strict
python -B -X utf8 -m unittest discover -s tests
Push-Location examples/emotional-companion
python -B -X utf8 -m unittest discover -s tests -p test_time_integrity.py
python -B -X utf8 -m unittest discover -s tests
Pop-Location
~~~

修后 JSON 按 LF 计算 SHA-256 为 `3744a8e80eae0190c5a56b23654bf738a2b98aa8490502b9f6034d0d5df96629`。之后若产品源码变化，重新检查行为可仅用 `--strict`。逐字节和探针摘要复现须使用本次受测源码。此处的 `--match` 比较了完整 JSON 的解析结果。

### 复验 GitHub 上的旧基线

本地基线 `02addf8d7a39db9129b6ebe87420524b33b6b40a` 和 GitHub 研究分支历史中的 `1f61d1a9953b38bcee756fb738c683ce3a61043e` 都指向 Git tree `bc4ec9491d1ad3c4f0ad8e40ba6a66282bd4db40`。本次分别执行过本地 `--archive` 和 GitHub 对应源文件的 `--checkout`。二者均保留原来的 43 项检查和 31 段历史，扩展后均复现 36 项未达预期。GitHub 版本输出的 LF 文件 SHA-256 与仓库基线匹配，为 `2462fd4af0e867df016597b274db62f52474bbc84aba3185a71519fc0442b194`。

如果本地包含上述 GitHub 提交，可在含检查器的新版本根目录执行以下命令。仅导出被测产品文件到新的临时目录。旧版预期有失败项，使用 `--match` 检查能否精确重现，不开启 `--strict`。临时目录保留以供核查。

~~~powershell
$rev = '1f61d1a9953b38bcee756fb738c683ce3a61043e'
$stage = Join-Path ([IO.Path]::GetTempPath()) ("echo-r26-" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $stage | Out-Null
$src = @('app.py','web_music.py','web_profiles.py','web_transcript.py','profile_vault.py',
         'tests/test_web_profiles.py','examples/emotional-companion/main.py',
         'examples/emotional-companion/core','experiments/live_review/fixtures.py')
git archive --format=zip --output="$stage/base.zip" $rev -- $src
if ($LASTEXITCODE -ne 0) { throw 'Missing Git object or incomplete export' }
Expand-Archive -LiteralPath "$stage/base.zip" -DestinationPath "$stage/base"
python -I -B -X utf8 experiments/live_challenge2/run.py --checkout "$stage/base" --prefix experiments/live_challenge2/first.json --match experiments/live_challenge2/baseline.json --out "$stage/replay.json"
if ($LASTEXITCODE -ne 0) { throw 'Baseline mismatch' }
Get-FileHash "$stage/replay.json"
~~~

有原始本地提交历史时还可按[基线说明](R26_CHALLENGE.md)运行 `seed.py` 和 `--archive`。本次旧表重建与固定的 legacy.json 完全一致。中间阶段的复验可将导出版本换成 `43f481c61b2e0e8ce29d15a52b39b028822edf08`，移除 `--prefix` 与 `--match` 及各自参数，保留 `--out`。本次中间输出的 LF 摘要为 `f9138408030c68315934c0d3350823fa26f29677ca58799d710c8d328f87b47c`。

## 局限

- 这里使用中文日期和语境规则，无法完整覆盖隐含年份、指代、跨句更正、多个事件混在同一句等情况。无明确日期的“计划”仍依赖上游提取。有歧义时可能拒绝合法更正，用户可按来源在记忆管理中核对。
- 暂无持续状态的可靠有效期模型。回答“现在”沿用最近可核验的当前值，不能证明该值至今未变。明确日期查询按已记录的日或月匹配，不自动填补两次事件之间的空缺。区间展示受五条检索预算约束。
- 迁移不会追溯修正缺失原始时间证据的旧数据。已撤回、缺少回执或无法唯一判定时允许没有当前值。未验证真实部署环境中的所有数据库版本和并发方式。
- 65 项反例和额外开发测试均已用于改动决策。还需用新建、冻结、未参与开发的多会话交互与真实模型检验。当前证据支持可复现的软件行为修复，无法证明科研方法领先。
