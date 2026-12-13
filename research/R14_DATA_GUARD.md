# R14P-3 数据访问审计

**2026-12-13，开发验证。** [获取入口](../experiments/procedure_release/fetch.py)只处理一个已登记计划列出的整组模拟人物。它校验来源与可见输入，输出一行 JSON 回执。它不启动模型、不生成预测、不读取评分成员。本次仅验证本机 `user_a` 开发包，并用虚构归档测试多人物流程。没有读取其余三人的归档、画像或任何评测运行目录，没有实际测试在线下载。本文不报告偏好预测成绩。

## 复现

在仓库根目录使用与 [suite.py](../experiments/procedure_suite/suite.py) 冻结时一致的环境。下例路径对应本次工作区，Windows 上使用 Python 3.12.10。测试仅在测试代码所在目录短暂创建合成文件和临时计划。

```powershell
$py = '../../work/phase2/lm-lock/Scripts/python.exe'
$dir = 'experiments/procedure_release'
& $py -I -B -X utf8 "$dir/test_release.py" -v
& $py -I -B -X utf8 "$dir/test_release.py" -v --dev-root '../../work/phase2/proc-public'
```

第一条可完全脱离数据运行，跳过一项开发测试。第二条额外读取已缓存的 `SHA256SUMS` 和 `user_a.tar.gz`。临时测试用模型与服务端指纹均为占位值，只用于走通相同的计划校验，不可用作正式授权或回放。

正式调用前，须核对计划里的全部人物、本次开放范围和预先留存的 SHA-256。下例的 `$Plan` 是冻结的 JSON 文件，`$FrozenSHA` 从独立留存的冻结记录获得，`$Root` 指向仓库外专用本地目录。**不得用待验计划现算摘要来替代先前登记的值。** 以下命令默认只读，不增补文件。

```powershell
$access = @('--plan', $Plan, '--sha256', $FrozenSHA, '--release', '--root', $Root)
& $py -I -B -X utf8 "$dir/fetch.py" @access --offline
if ($LASTEXITCODE -ne 0) { throw 'R14P access check failed' }
```

只有在正式授权开放计划中**所有人物**后，才能移除 `--offline` 以补齐文件。此时可加 `--sums-from <路径>` 指向另一份名为 `SHA256SUMS` 的本地原件，例如从固定版本的 Git blob 保存的原字节，避免重复请求清单。该参数与 `--offline` 互斥。摘要不符时拒绝使用，没有静默修复或备用版本。数据到齐后用同一参数加 `--offline` 再核验，保留成功回执与冻结标识。不能附加 `--actor`、临时换组、缩写或重复选项。

## 如何判断有权读取

1. [注册核验](../experiments/procedure_release/guard.py)要求显式 `--plan`、`--sha256`、`--release`。它先固定[来源声明](../experiments/procedure_public/sources.json)、[选样协议](../experiments/procedure_public/selection.json)和[公共解析器](../experiments/procedure_public/mempabench.py)的源码摘要，统一行尾为 LF。再调用 `suite.verified_plan` 按**原文件字节**验证计划摘要、拒绝重复 JSON 键、重建环境、方法、预算与控制文件指纹。只接受当前 R14P-3 定义，支持已登记的 2,400 和 6,144 字符指导预算。获取阶段不打开模型二进制，真正回放前仍须由原套件核对二进制指纹。
2. 人物列表必须非空、无重复，逐人归档摘要映射必须与注册表精确相等。四个公开 SHA-256 标识的完整映射也单独锁定，按键排序、无多余空白的 UTF-8 JSON 的 SHA-256 是 `47a00fc73f81b34830d4e053a4f309a09ca7eed4e59def3b33013ec1d59c20a8`。新增方法由套件重建计划审查，获取器不维护另一份方法清单。
3. 只按计划拼出确定的文件名，不遍历缓存。不因其他人物已有文件而读它。官方清单固定为 `191cd70b1d49b0004551c315ed70b2b021c9935c1baa07608200478e911ba393`，实测 11,560 字节、96 行。核对原字节后，再验证所选轨迹条件对应的四行路径及摘要全部相符，重复、缺失、多余同条件文件均拒绝。先检查所有已存在的目标再联网，发布前与最终出具回执前复查计划和代码。
4. [缓存与传输](../experiments/procedure_release/cache.py)仅向固定版本请求清单与已登记对象。拒绝代理自动发现、非 HTTPS、异常端口、带凭据 URL 和未列出的重定向主机。域名取自 [Hugging Face 下载文档](https://huggingface.co/docs/hub/models-downloading#downloading-behind-a-proxy-or-firewall)，另兼容旧的 [Xet Bridge](https://discuss.huggingface.co/t/download-via-xet/178100/1)。[Python ProxyHandler](https://docs.python.org/3.12/library/urllib.request.html#urllib.request.ProxyHandler)使用空代理字典。服务器或 CDN 后续变更可能导致拒绝，不能据此跳过摘要。命令行通过 [Python 审计钩子](https://docs.python.org/3.12/library/sys.html#sys.addaudithook)限制连接和子进程，只有显式获取文件时临时允许网络。钩子用于拦截误调用，无法对抗恶意代码。

## 从压缩包到输入指纹

[选择性读取](../experiments/procedure_release/approved.py)先匹配完整压缩包 SHA-256。压缩文件限制 8,000,000 字节，膨胀流上限 64 MiB，成员数上限 10,000，每个批准记录须小于 2,000,000 字节。只接受本人物、既定轨迹目录下的常规文件，拒绝路径越界、重复、链接、特殊成员和额外非零尾部。安全界限按开发包与固定版本设定。其他人物如有合法格式差异或超限，必须停止并记录，不临时放宽、更换人物或改分母。

第一遍只打开会话计划，复用原始解析器的 `_schedule` 校验 94 个普通会话、5 个脚本变化、5 个变化前探针和 28 个最终探针的顺序。只要特征文件集合与该顺序不完全匹配，就在打开任何对话前终止。第二遍只对这 132 份记录调用 [TarFile.extractfile](https://docs.python.org/3.12/library/tarfile.html#tarfile.TarFile.extractfile)。使用既有 `_session` 和 `_probe` 保留可见对话、已公开的动作与事件、首个决策的前缀。回执只列摘要、大小、来源方式、计数与 `suite.feature_identity` 的指纹。它包含控制用人物代号，不可直接拼进提示词。

**原压缩文件内仍有评分内容。** gzip 为顺序格式，校验摘要和扫描流必然经过其他成员的字节。程序不会将评分成员作为记录打开、转成文本、落盘解包或送入模型。批准的对话文件本身也可能含隐藏属性和决策之后的内容，解析器会筛选可见字段并截断探针。整个压缩包原样保留在外部目录，供后续独立评分核验。数据检查不能代替模型输入隔离。回放仍应使用原套件的按时点切片、独立账本与评分前检查。

## 恢复与边界

- 缓存缺文件时按对象续传，实际重取缺失的整个对象。先校验内存中的字节，写入同目录专用临时文件、刷新并复读。Windows 使用 [os.rename](https://docs.python.org/3.12/library/os.html#os.rename) 的目标已存在拒绝语义，其他平台使用 [link](https://man7.org/linux/man-pages/man2/link.2.html) 后删除本进程的临时名。若另一个写入者抢先完成，只有重新读取完全匹配的目标才成功。既有错误文件保持原状，避免把损坏缓存当作首次获取。
- 超时后重跑同一命令，完整清单和已验证对象不会重写。崩溃残留的 `.partial` 不作为输入。缓存出现错误摘要、链接、目录交叉或不完整硬链接时，检查并保留原处现场，改用独立新目录。此处仅在 Windows 本地文件系统实测，没有验证 POSIX 断电行为、网络盘或多进程持续竞争。
- 这是受信任机器中的实验流程约束。它假设本机源码、依赖、解释器、登记来源和缓存父目录可信，无法证明 SHA 来自第三方签名，无法阻止掌握源码的人另造计划、绕过入口、在检查后替换文件或直接读压缩包。旧的开发下载器和其他程序入口未改动。回执记录四份执行源码的 LF 摘要，独立于现有套件原有指纹。核验时还应比对审阅过的代码版本。

## 实测与证据

[测试脚本](../experiments/procedure_release/test_release.py)在禁网条件下运行，**19 项合成测试和 1 项本地开发核验全部通过**。覆盖错误的计划摘要、人员和归档映射、来源漂移、清单漏行、额外同名行、隐藏字段哨兵、越界和重名成员、额外轮次、链接、膨胀上限、状态码和响应摘要异常、未登记传输、写入冲突、中途失败与重启。合成测试直接跟踪每个被打开的成员，并将评分接口替换为一旦调用就报错的函数。另在命令行独立验证正确计划返回 0，错 SHA 返回 1，漏参数返回 2。

| 开发包检查项 | 实测值 |
| --- | --- |
| 压缩包字节 / 文件成员 / 已打开记录 | 1,696,673 / 1,777 / 133 |
| 会话 / 消息 / 探针 | 99 / 864 / 33 |
| 原始渲染字符 / 紧凑视图字符 | 434,109 / 175,347 |
| 压缩包 SHA-256 | `46267ef083392f5e0256efd80cd91a07af8a50e357ad51388ddf1041e6fbccc8` |
| 可见会话摘要 | `8914c5e7ec334e0c826a65d571924e90b6c1407f40e0344b1499c7f7de5bd40a` |
| 探针及其控制时点摘要 | `48dd01bf686eac3a28f0c566ec79adda64c088d9fe764731967cdebaae47227e` |

原套件 `suite.feature_only` 独立走原有归档读取路径后，全部六项 `feature_identity` 字段与本入口一致。两者共享相同的字段解析函数，因而不能据此证明字段的语义筛选绝对正确。单个模拟人物的一致性也不表示其他三人通过，或用户确实认同历史动作。

轨迹来自 Li 等人的 [MemPABench](https://arxiv.org/abs/2610.30485)，[项目版本](https://github.com/mempabench/mempabench/tree/45dea874cc5cf9dad4bec5646cd2456eaab5bc3a)和[数据版本](https://huggingface.co/datasets/mempabench/mempabench-traces/blob/8512718161b8d7119221ee537a66efcebc15fb7c/README.md)分别固定。数据按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 标注。此处按项目选样协议限制第一轮与可见字段，独立编写获取和核验程序，不分发原文、个体画像、压缩包或评审记录。
