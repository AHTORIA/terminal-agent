# R25　撤回、称呼与关怀从存储到实际交付

2026-12-13。Echo Studio 和命令行的普通聊天。用户记忆取自临时数据库里的合成输入，在线服务禁用，模型是故意会漏提取、错误归因、过度召回或无条件放行的离线脚本。网页通过真实 Streamlit AppTest 和临时 SQLCipher 档案。没有使用聊天记录导入，也没有用真人对话。前两阶段独立的 [R22 修复](R22_REPAIR.md) 保留。

## 证伪与结果

[44 项冻结检查](../experiments/live_review/README.md) · [原始输出](../experiments/live_review/baseline.json) · [修后输出](../experiments/live_review/repaired.json)

* 修前 af45e39 重放两次，28 项违反预期，另 16 项为原有保护或对照。检查代码在 01c3259 独立提交。跨轮泄露涉及工具回执、字段名、旧历史和并发撤回。首轮接入后仍有派生键反例。最终两次完整运行的输入摘要和 44 项观察逐项相同，未满足项为零。
* 这是针对代码构造的开发回归。样例参加了修复决策，可以说明这些反例不再复现，无法估计真实发生率、用户信任、助益或泛化。模型真实运行单列在 R14P 和整图实验。
* 旧测试先后发现几处回归。对“今后请先陪我安静一会儿”的“一会儿”误读为记忆有效期，把本应保留的引文截断，关怀审查误拦本轮合法的问候，关闭关怀后暂停记忆把持久档案版本交给临时身份。修正后保留原断言并增测。最终陪伴模块 183 项和仓库入口 78 项通过，R22 的离线及界面复核通过。各组相互重叠，不相加当成独立样本。

## 普通聊天中的约束

1. [管理](../examples/emotional-companion/core/management.py)识别带前缀的直接管理请求，转到本地核对，绝不按模型输出直接删除。扩展“不要存档”“不允许记录”等拒绝。停用记忆仍可能向配置的服务发送本轮请求，不应把它描述成无网络聊天。网页暂停使用不同身份和临时库。
2. [写入](../examples/emotional-companion/core/memory.py)和[显式范围](../examples/emotional-companion/core/explicit_scope.py)把时间词限制在支持指令的原始分句或直接条件内。旧的全句搜索会把“以后我会去散步。今天先听我说。”误存为长期指令。指示性称呼需核对本人、时限与否定。明确长期撤回即使在空提取下也停用原称呼，仍可由用户查看历史；仅本轮禁用不抹除将来偏好。历史记录和删除操作分开。
3. 写入事务内记录引发当前修订的轮次。网页和命令行在新请求前对照版本，更正产生的新版本清理旧对话并保留本轮交付，失败可用相同轮次重试。外部撤回引起的冲突中止旧请求。写稿前、审稿前和发布前核验已提交轮次、输入摘要、事实、任务与工具，即使没有召回任何一条事实。无法追回已经交给服务的请求。
4. [音乐工具](../examples/emotional-companion/core/music_record.py)只按本轮用户的文字保留有限曲风值，拒绝把模型填入的上一轮地点写进参数或结果。未验证的旧自由文本回执不向用户冒充新执行，也不参与重试。在相关失效事务内隐藏旧详情。按照服务接口用汉字字符串作兼容分类，曲风不能用作情绪证据。
5. [字段隐私](R25_KEYS.md)核对从历史、计划或旧字段复制到另一记录键名的标识。保留第二句独立原文，用空闲中性字段隔离。旧数据在撤回前对可能受污染的字段及索引一起处理。旧键本身包含待删值且无法证明同字段时，管理页仍可拒绝改写，可选择删除和重新声明。旧孤儿键的额外遮挡只保护高置信编号。
6. [关怀](R25_CARE.md)把日期、事件是否取消、用户是否愿意跟进分开。显式拒绝不等同于客观事件取消。沉默后用户点名询问保存的活动，可以读到原来记录的安排。已取消的任务不作为当前事实，原句仍可在管理页查看。删除单条来源对已占用的当天额度只保留用户和日期，移除任务和轮次。整个账户清空也清额度。当前系统没有主动向用户发送外部消息。
7. [草稿审查](../examples/emotional-companion/core/support.py)拒绝易识别的施压、排他要求、把建议伪装成询问以及停聊后的追问。即时策略证据不能绕过这些检查。没有打开任何真实用户随机探索或在线自改提示词。

## 复现

使用项目 Python 环境，先在仓库根目录执行。测试无需模型下载和 API 密钥。原始归档要求本地历史含 af45e39，只有远端阶段树时使用[等价工作目录](../experiments/live_review/README.md)与原版收据核对。

~~~powershell
python -I -B -X utf8 experiments/live_review/run.py --archive --match experiments/live_review/baseline.json
python -I -B -X utf8 experiments/live_review/run.py --strict --match experiments/live_review/repaired.json
python -I -B -X utf8 experiments/governance_probe/probe.py --require-fixed
python -I -B -X utf8 experiments/governance_probe/ui_replay.py --require-fixed
python -m unittest discover -s tests -p "test*.py"
Set-Location examples/emotional-companion
python -m unittest discover -s tests -p "test*.py"
~~~

后续若产品源码有改动，历史摘要预期不同。用 --strict 运行当前行为断言，用 --checkout 对准该阶段目录复核历史证据。避免把内容缓存放到 Git。

## 尚不具备的保证

自然语言的隐含归属、否定、时间与私人标识不能靠词法规则完全确定。短独立名字仍兼容旧式自我介绍，开放场景可能误记。旧自由文本缺少来源映射，移除导出里的残留不代表对外部备份或既有服务日志做了物理擦除。未识别明确取消时仍可能错误跟进。多个设备没有分布式一致性证明。接下来在历史封存后单独检查真实图的送达与支持，不以降低拒稿门槛换送达率。
