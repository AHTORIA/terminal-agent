# R14P　开发集动作反馈独立模型判读 A

[判读表](../experiments/feedback_annotation/rater_a.json) 由一名语言模型评阅者逐项阅读后给出。它仅供诊断，未经人工核准，不能当作用户真实意图或基准金标准。

## 观察与判读

本轮仅取公开合成人物 `user_a` 的 `mp.load(...)[0]`。按时间逐段执行 `interface.compact`，每次显示当前段 `render` 的可见内容，先记录该段全部动作，再进入下一段。没有动作的段不出题。中断后从已记录的位置继续。未查看探针、答案、原始隐藏字段、其他评阅者判读或已有模型预测。未调用外部服务或词典分类器。评阅者此前参与该接口审查，知道任务定义和动作类别。各段在同一评阅会话内顺序呈现，判定依据限于本段，未逐段重置模型上下文。

每行按 `[会话序号, 段内动作序号, polarity, scope, domain]` 存储。序号从零开始，仅统计助手可见动作，忽略未标动作的回复。同段多动作分别定位，后一个动作不能借用它出现之前的用户反应。

- 极性针对标记设置本身。`+` 表示认可，`-` 表示反对，`?` 包括缺失、冲突、只复述经过、仅确认业务结果，或无法判断用户是否评价该设置。用户明确要求某一种做法且在该段反馈中可确认对应关系时，也能辨认方向。若实际回复偏离标记设置，不能将对实际做法的批评直接算作反对标记。助手自己的解释、承诺和推断不能代替用户反馈。
- 适用范围只看用户对该交互方式的明示限定。明确仅限当次或例外记 `temporary`，明确长期要求记 `standing`，其余记 `unspecified`。任务日期、当下压力、一次性的执行授权及对本次结果的满意，本身不能确定偏好期限。
- 任务环境按当前所办事项区分 `professional`、`personal` 和 `unclear`。混合事务优先看动作服务的直接目标，线索不足时保留不确定。

## 数量与核验

99 段中 7 段无动作、91 段各 1 次、1 段有 2 次。共 93 次可见动作，93 条判读。重新按可见动作生成全部二元序号，与文件逐项一致，未发现缺失、重复、越界、非法枚举或段内跳号。

| 维度 | 数量 |
| --- | --- |
| 极性 | `+` 38，`-` 22，`?` 33 |
| 适用范围 | `unspecified` 93，`temporary` 0，`standing` 0 |
| 任务环境 | `professional` 46，`personal` 46，`unclear` 1 |

没有观察到满足本轮明示门槛的范围限定，无法据此检验临时与长期两类的识别能力。压缩文本可能省略关键信息。`?` 不应并入反对或认可，统计时应保留全体分母和方向可判的覆盖量。

| 动作属性 | 次数 | 动作属性 | 次数 |
| --- | ---: | --- | ---: |
| autonomy_level | 7 | capability_boundary | 7 |
| emotional_engagement | 6 | guidance_level | 6 |
| information_elicitation | 6 | proactive_outreach | 6 |
| process_visibility | 6 | reasoning_visibility | 5 |
| solution_breadth | 8 | task_expansion | 6 |
| tone_formality | 8 | topic_management | 8 |
| uncertainty_expression | 8 | verbosity | 6 |

## 指纹

源版本 `8512718161b8d7119221ee537a66efcebc15fb7c`。下列摘要均为 SHA-256。结构化值用 `json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))` 编码为 UTF-8 后计算，文件项按实际字节计算。

| 项目 | SHA-256 |
| --- | --- |
| 开发归档 | `46267ef083392f5e0256efd80cd91a07af8a50e357ad51388ddf1041e6fbccc8` |
| 99 段压缩文本列表 | `8914c5e7ec334e0c826a65d571924e90b6c1407f40e0344b1499c7f7de5bd40a` |
| 二元序号列表 | `872fbc1469c1f6482c0f91f17208bd3838415965c66c8143799d68e3d18be5bf` |
| 规范化判读数组 | `1541218fabfe1d051805cf42ade63063145c57b22aef9481cede657439074032` |
| `rater_a.json` 文件 | `e8453463081fa52b8bbcb95b5d238bf6d139ec6ab035c26f2bb73e1c3f3ded53` |
