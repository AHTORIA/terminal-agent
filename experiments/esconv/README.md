# ESConv 数值验证

完整结论、反证和适用边界见[独立报告](../../research/ESCONV.md)。本目录只测试八类支持策略的下一步预测。应用不会载入这些训练数据、统计量或模型。请只在非商业学术研究场景复现。执行 `prepare.py` 前请阅读[作者说明](https://github.com/thu-coai/Emotional-Support-Conversation/tree/f262d062ad74cb39b17ea476facc81568ddcba24)和[数据卡](https://huggingface.co/datasets/thu-coai/esconv/blob/32c54c15e7651cd68dfab18eee39f63ff0cc1e82/README.md)。

## 无网络复查

以仓库根为当前目录，使用已装实验依赖的 CPython 3.12。环境和耗时随每一阶段结果一起保存。只跑本实验可在独立虚拟环境安装 `numpy==2.5.5 scipy==1.18.1 scikit-learn==1.10.0 threadpoolctl==3.8.0 psutil==7.2.2`。

```text
python experiments/esconv/checks.py
python experiments/esconv/audit.py results/esconv
```

第一条只用合成整数序列。第二条只读仓库中的无序计数，独立计算 25 组结果的准确率、八类宏 F1、对话平均准确率、负对数损失及可核对子群汇总，重算全部三项主对照、区间、整段交换检验和 Holm 校正。它会拒绝代码、冻结配置或计数摘要的指纹错配。无需模型服务或数据原文。

## 从源头复跑

以下跨平台命令默认使用仓库**外部**全新的兄弟目录 `../esconv-replication`。不要指向真实档案、个人对话或受版本控制的位置。Windows 在 Git 仓库根的 PowerShell 中逐条运行即可。运行前先选择正确的 Python 解释器。

```text
python experiments/esconv/prepare.py ../esconv-replication/structure
python experiments/esconv/run.py select --cache ../esconv-replication/structure --out ../esconv-replication/valid
python experiments/esconv/run.py test --cache ../esconv-replication/structure --selected ../esconv-replication/valid/selection.json --out ../esconv-replication/test --local-traces ../esconv-replication/private
python experiments/esconv/audit.py ../esconv-replication --cache ../esconv-replication/structure --local-traces ../esconv-replication/private
python experiments/esconv/style_diagnostic.py --cache ../esconv-replication/structure --out ../esconv-replication/style.json
python experiments/esconv/check_published.py --cache ../esconv-replication/structure --local-traces ../esconv-replication/private --results ../esconv-replication --out ../esconv-replication/published.json
```

- `prepare.py` 联网读取固定版本的官方六个文件，原文只在进程内用于核对切分和去重。脚本直接输出整文件校验值与汇总，外层缓存只保留角色与策略的整数序列及清单。网络受限时复用已通过校验的结构缓存，跳过首行。
- `select` 遍历 92 个配置，仅用训练与验证数据。`test` 校验选择文件和代码摘要后再打开测试数据。复跑属于同一测试集的复核。需要重新实验时使用新目录，保留旧结果。
- `audit.py` 带两个可选参数时，还会验证本地逐轮预测、每个标签、逐类混淆矩阵和子群分数，调用 scikit-learn 核对。`turns.npz` 使用纯数值格式，读取时禁用 pickle。训练序列、结构缓存和此文件请始终留在本地。
- `style_diagnostic.py` 仅在原有训练集内做五折机制反证。`check_published.py` 另行联网只读核对 S3-ESC 公开数值，不取权重或执行第三方代码。可省略最后一步，主实验完整保留。
- 每个目录或文件采用排他新建。中断时先检查已写出的清单，再为未完成的阶段换一个新目标。随机数来自固定种子，第三方数值实现跨平台可能有细微差别。计时、操作系统和开始时间会变化，不能以整个新文件的字节哈希来判断模型得分是否复现。

## 产物协议

[主协议](PROTOCOL.md)先于验证选参。另有[公开预测复核](EXTERNAL_CHECK.md)和[机制诊断](STYLE_DIAGNOSTIC.md)，后两项均属探索性。`results/esconv/valid/selection.json` 保留所有配置和验证结果。`test/report.json` 的矩阵按真实行、预测列排列。`test/strata.json` 存分组统计。`counts-*.jsonl` 每行一段对话，`target` 是八类总量，每个 `predictions[方法名]` 依次给出预测数向量、逐类命中数向量与对话总负对数损失。复读法不提供对数损失。为免复读法暴露原始标签顺序，公开文件不保存逐轮标签或概率。摘要行号可与公开语料顺序关联，不能视为差分隐私或不可链接承诺。
