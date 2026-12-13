# R21 复算与原始运行

[登记与推导](../../research/PRE_RELEASE_R21.md) · [完整逐方法结果](../../results/stability/R21.md) · [独立核验与反例](../../research/R21_AUDIT.md) · [生成器公开约定](../stability_world/PROTOCOL.md)

使用独立仓库根目录。所有文件是程序模拟或数学计算，无模型推理、网络请求、真实聊天或用户数据。参考环境为 x64 CPython 3.12.10 和 NumPy 2.5.5。世界生成与预测本身只需标准库。复算程序核对冻结的 23 项文件摘要、Python 和 NumPy 版本。原始方法和开发记录在 GitHub [268460e1](https://github.com/AHTORIA/terminal-agent/commit/268460e16d9802ad055f188c2b5075d261239fb0) 先于保留组生成。配套统计结果和复核脚本随之后的提交发布。

从已归档的逐人计数恢复、复算并校验 20,000 轮自举、100,000 轮随机翻号、个体平均、各场景结果和所有方法的报告。第二套实现独立给出精确翻号。PowerShell 示例中 python 指向已安装 NumPy 的独立解释器。

~~~powershell
$lock = 'ab34603435381bce904bf359d1cb6da46a06cf5978a60c982c99b046a0987162'
python -I -B -S experiments/stability/test_policy.py
python -I -B -S experiments/stability/test_panel.py
python -I -B experiments/stability/test_analysis.py
python -I -B experiments/stability/trial.py --sha $lock --dev --report results/stability
python -I -B experiments/stability/trial.py --sha $lock --report results/stability
python -I -B experiments/stability/report.py
python -I -B experiments/r21_audit/test_review.py
python -I -B experiments/r21_audit/review.py --verify experiments/r21_audit/receipt.json
~~~

从零重建时，为两个阶段各指定一个仓库外的空目录。结果文件不覆盖旧内容。每名参与者的详细预测、状态、证据和输入摘要均保存在外部目录，publish 文件夹包含可公开的无损紧凑逐人计数与聚合。每一行的 history 字段可核对轨迹。每个阶段的统计摘要应分别为 ddf80c4ab8c1de4704dc956b75bd3ab86411f685b852a8a7ace3cadd4f3e28e1 和 05ff11dc2908900f85b8497ad6d3d42d7eb5ef23a57318534840b366e34ce2aa。

~~~powershell
python -I -B -S experiments/stability/development.py --out ../r21-development --match
python -I -B -S experiments/stability/matched.py --dev ../r21-development --out experiments/stability/thresholds.json
python -I -B experiments/stability/trial.py --sha $lock --dev --archive-dev --out ../r21-development
python -I -B experiments/stability/trial.py --sha $lock --release --out ../r21-reproduction
python -I -B experiments/r21_audit/review.py --details ../r21-reproduction --verify experiments/r21_audit/receipt.json
~~~

初次开发先运行无 --match 的开发程序，使用原始决策匹配阈值。上述复现直接带上已冻结标尺，校准器在拟合前删除所有 matched_ 项，逐字节验证新标尺等于原文件。登记记录使用 LF。若要在同一模型上探索新条件，请建立新问题与独立世界。公开后的 test 与 null 只作回归和事后解释。

## 怎样看结果

* [8 项联合判定](../../results/stability/test-null-tests.json) 中的 K1、K5、K8 通过，K2、K3、K4、K6、K7 未通过。K1 检验双侧中心化，贡献集中在 X03、X07。K2 未能证明优于独立岭回归。K3 和 K4 不支持在相近改动率下优于简单门槛和整日撤回。K5 即时建议在变动者中比稳健默认快，但与 k0 相比没有对应优势。K6 加强抵消旧经验会过度改动。K7 在无偏好世界减少越界，也大幅减少有偏好世界的越界。K8 错换减少的同时，准确率显著下降 1.55 个百分点。通过的仅是预先写下的折中上限。
* 事后看，adv_withdraw 的方向准确率为 77.47%，是这 77 个标识中最高的一条，不赋予独立获胜资格。默认不学习的 none 在变化后首周也有 53.2% 的准确率。仅凭变化后的正答率会误以为不更新是最快的适应。另一项反例是 k1 在 null 中 0 人越过证据边界，却有 137 人达到一次明确断言强度。不能把低越界数当作误学已受控制。
* 单进程 CPU 首次运行，两个独立世界各 192 人。预测调用累计墙钟秒数按方法族计，test / null 为区间族 6.610 / 7.024，独立控制 9.475 / 9.736，GHJ 14.162 / 15.868，简单控制 1.225 / 1.453。每组包含不同数量的共享计算，未计生成、统计和文件写入。运行时机器另有本地推理任务，时间不能直接比较单个算法延迟。
