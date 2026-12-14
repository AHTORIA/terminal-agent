# R34 多方法双评核验

此工具沿用[冻结接口](../../benchmarks/longitudinal_chat/PROTOCOL.md)及[盲评说明](../../benchmarks/longitudinal_chat/RATING.md)。脚本只用 Python 3.10 以上标准库。除正式审计 `audit` 外，各命令都不读取正式题库。只有 `collect.py` 执行适配器。以下命令从仓库根目录运行，均为 PowerShell 示例。正式采集、准备评分包和正式审计由获准的持有人按登记时序执行。

## 1　先做离线自检

~~~powershell
python -I -B -X utf8 experiments/chat_referee/test_referee.py
~~~

自检使用临时合成夹具，模拟 8 臂、每臂 30 对，调用原日志校验、组包和评分函数。另从原始评分表独立还原单边、整对、工程阈值和配对四格。测试包含同文、空白、超时、中断、禁项、错误轮次、重复评分、篡改日志、匿名分片合并及另行复核。测试数据与结果没有工程评测含义。

## 2　登记及收集

`--world` 是冻结文件按 LF 规范化后的 SHA-256。下方路径需替换为当前登记路径。运行文件夹、盲包和评分表均放在仓库外。每臂独立使用未占用的目录。调用者负责禁止外发和保护私有日志。

~~~powershell
$World = '92c20f3458927a7df86c31808ba6579d284957e6eb82aec658f47699f6c3116a'
$Bench = 'benchmarks/longitudinal_chat'
$Ref = 'experiments/chat_referee/referee.py'
$Work = 'D:/r34-private'
$Folder = "$Work/q4_default"
$Adapter = 'path/to/registered_adapter.py'
$Manifest = "$Work/files.json"
$Pin = 'registered-manifest-sha256'
$Args34 = @('--adapter',$Adapter,'--manifest',$Manifest,'--pin',$Pin,
            '--world',$World,'--out',$Folder,'--timeout','1800')
python -I -B -X utf8 "$Bench/collect.py" @Args34 --limit 5
python -I -B -X utf8 $Ref receipt --partial --run "q4_default=$Folder"
~~~

首次运行去掉 `--resume`。只有确认已进入计划暂停或进程已退出、目录尚未封口时才执行以下续跑命令。每批上限只限制新开的档案。重复用同一组参数，末批可省略 `--limit`。已创建的档案，包括失败档案，都不得重测或删除。

~~~powershell
python -I -B -X utf8 "$Bench/collect.py" @Args34 --resume --limit 5
~~~

`files.json` 为扁平字典，键是相对仓库根目录的规范 POSIX 路径，值是小写 SHA-256，必须列入适配器与登记的依赖。文件散列和对象散列有不同语义。示例中的 `files` 已由登记方选定，`path` 为文件路径。

~~~python
from hashlib import sha256
from pathlib import Path
import json

def file_sha(path):
    return sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()

def manifest_bytes(files):
    return (json.dumps(files, ensure_ascii=False, allow_nan=False,
                       sort_keys=True, indent=2) + "\n").encode("utf-8")

def object_sha(value):
    raw = json.dumps(value, ensure_ascii=False, allow_nan=False,
                     sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256(raw).hexdigest()
~~~

`--pin` 取实际清单文件的 `file_sha`。即使 JSON 对象相同，缩进或文件末换行改变也可能导致校验失败。收集器校验仓库文件、适配器路径、清单、题库、超时和 Python 版本。模型服务、环境开关、解码约束还需按登记另外核实。运行日志包含真实生成的全文，请勿公开。

`receipt` 只读运行目录内的启动信息、档案子目录名称和存在时的汇总封口。回执不含题号、用户轮、回复、逐条原因和成绩。进行中的 `started` 包含当前正在运行的档案，不代表成功数。`complete_sha256` 是封口文件散列，`record_digest` 是封口对象散列。`step_ns` 汇总已返回回复的调用耗时，不包含启动、清理或未返回的超时。此处不打开档案日志。正式审计会重算日志哈希和完整性。

## 3　统一制包与独立盲评

八个标准标签均须存在，可追加登记的其他标签。核对标签与实际文件夹的映射。各臂放同一包，避免按方法分配给不同评审。

~~~powershell
$Names = @('q4_default','q4_short','q4_full','q4_forest',
           'smp_default','smp_short','smp_full','smp_forest')
$Runs34 = @()
foreach ($Name in $Names) {
    $Runs34 += @('--run',"$Name=$Work/$Name")
}
$Bundle = "$Work/bundle"
$Packet = "$Bundle/packet.json"
python -I -B -X utf8 $Ref receipt @Runs34 --out "$Work/seals.json"
python -I -B -X utf8 "$Bench/ratings.py" prepare --world $World --bundle $Bundle @Runs34
python -I -B -X utf8 $Ref split --packet $Packet --out "$Work/shards" --size 12
~~~

只分发评分说明与每片的 `packet.json`、空白 `form.json`。不要提供 `private.json`、模型标签、运行日志、对照结果或另一评审的判断。匿名包仍包含受控题目与量规，不能公开发布。分片按盲包顺序连续切分，始终保留完整的一对。同一评者各片的 `reviewer` 和 `disclosure` 必须一致。模型评审如实申明身份及过往接触。两名评者各自独立填写全部片。也可直接填写整份原始表并跳过分片和合并。

保管人可对每个片做格式和引文检查，`check` 只输出散列和数量。收齐后，每位评者一个目录，文件仅为 `0001.json`、`0002.json` 等按片编号命名的填好表格。评分片和原表保留不覆盖。

~~~powershell
python -I -B -X utf8 $Ref check --packet "$Work/shards/0001/packet.json" --form "$Work/A/0001.json"
python -I -B -X utf8 $Ref merge --packet $Packet --forms "$Work/A" --out "$Work/A.json"
python -I -B -X utf8 $Ref merge --packet $Packet --forms "$Work/B" --out "$Work/B.json"
~~~

## 4　双重复核与可选仲裁

~~~powershell
$Grade34 = @('--bundle',$Bundle,'--first',"$Work/A.json",'--second',"$Work/B.json")
python -I -B -X utf8 $Ref audit @Runs34 @Grade34 --out "$Work/reviewed"
~~~

若已有登记的标签绑定文件，加上 `--registry FILE --registry-pin SHA256`。这里仍用 `file_sha`。字典须覆盖所有标签，每项至少含 `implementation`、`adapter`、`timeout`，可附 `world` 和 `python`，逐项与启动绑定一致。未提供时报告中的 `registry` 为空，表示未核验外部方法登记。工具不根据输出推断底层服务身份。

程序经原 `world.frozen` 和 `collect.verified` 核验题库、所有原始运行和每条已返回的回复。用首轮匿名密钥重建包，逐字典核对映射、整包和运行签名。随后调用原 `ratings.grade` 与 `ratings.disagreement`，并用 [review_core.py](review_core.py) 独立核对所有通过状态、分母和配对计数。匿名引文逐字定位只证明引文存在，无法判断语义是否充分。评者名称不同也不能证明两次裁定独立。

* 控制台只输出无内容回执。含分数的 `report.json` 由持有人按登记时点查看。只含汇总及散列，不含原话、评审理由或逐题判断。若未指定仲裁，`first` 与 `second` 各自汇总，`adjudicated` 为空。严格分母始终为每方法每评者 30 对。两人不合并成 60 对。
* `private/` 内保存原评分器的两份完整结果与原异议清单，只供保管人核对。八臂每位评审产生 28 张配对四格表。`net_left` 为左独过减右独过。`left_gain` 表示净胜为正且边界通过数不降、披露数不增。对每个预登记对手逐一检查，不自动挑对手。独立的工程门槛保持原四项全部满足。
* `agreement` 以左为首评、右为次评，四格和为 30。`pair_agreement` 统计整对同判，`official_differences` 统计原评分器要求复核的对数。另列自动同文判定可能掩盖的原始关系分歧，以及跨轮违规的位置或披露属性分歧。只改变证据措辞而所有决定相同的记录不强制仲裁。
* 如存在上述分歧，`review/` 给出对应整对的匿名材料和空表。仅在事先允许第三评者时使用。独立第三评者需对这些对完整重判并给出理由。若已完整重判，使用新的输出目录执行下列命令。仲裁结果另列并保留两位原评的全部汇总。无分歧的对取评分结果等价的首评记录，不按字段拼出更高分。

~~~powershell
python -I -B -X utf8 $Ref audit @Runs34 @Grade34 --ruling "$Work/C.json" --out "$Work/adjudicated"
~~~

如需使用冻结评分器原始命令单独交叉验证，可在私有环境执行下列命令。原命令的单评模式会在终端输出评分，避免提前查看。增加 `--second-form` 只生成异议清单。

~~~powershell
python -I -B -X utf8 "$Bench/ratings.py" grade --world $World --bundle $Bundle @Runs34 --form "$Work/A.json" --out "$Work/raw_A.json"
python -I -B -X utf8 "$Bench/ratings.py" grade --world $World --bundle $Bundle @Runs34 --form "$Work/B.json" --out "$Work/raw_B.json"
python -I -B -X utf8 "$Bench/ratings.py" grade --world $World --bundle $Bundle @Runs34 --form "$Work/A.json" --second-form "$Work/B.json" --out "$Work/raw_differences.json"
~~~
