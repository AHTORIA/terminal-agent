"""Offline, metadata-only checks and Markdown export. Stdlib, Python 3.10+."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import posixpath
import re
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "records.json"
REPORT = ROOT / "research/PUBLIC_REGISTER.md"
PINS = "experiments/affect_public/pins.json"
STAGES = {
    "external": "使用或核对过的公开材料",
    "screened": "只做选型或文献核对",
    "reported": "只有原报告的数字",
    "internal": "容易与外部结果混淆的内部材料",
}
# No editable catalog path can extend this read boundary.
ALLOWED_PROOF = {
    "experiments/affect_public/PROTOCOL.md",
    "experiments/affect_public/README.md",
    "experiments/cloud_f/frozen/REPORT.md",
    "experiments/dynamics/R10.md",
    "experiments/dynamics/SPLIT.md",
    "experiments/esmemeval/SPLIT.md",
    "experiments/personamem/README.md",
    "research/AMEM.md",
    "research/DATA_SOURCES.md",
    "research/ESCONV.md",
    "research/EXPERIMENT_REGISTRY.md",
    "research/F_AUDIT.md",
    "research/GHJ_RESULTS.md",
    "research/LITERATURE_REVIEW.md",
    "research/MEM0.md",
    "research/R09_TEST.md",
    "research/R11.md",
    "research/R13.md",
    "research/R14P.md",
    "research/R14_LOG.md",
    "research/R14_PILOT_REAL.md",
    "research/R15_BOUNDARY.md",
    "research/R18.md",
    "research/R20_AFFECT.md",
    "research/RESEARCH_LOG.md",
    "research/RESEARCH_STATE.md",
    "research/SCALE.md",
}
# This paper is the only supplementary link verified outside project reports.
EXTRA_URLS = {"babi": {"https://arxiv.org/abs/1502.05698v10"}}
FIELDS = {
    "id", "stage", "rounds", "name", "material", "source", "version", "license",
    "scale", "split", "verified", "limit", "evidence", "implementation", "results",
    "sums", "level",
}
TEXT_FIELDS = FIELDS - {"rounds", "source", "evidence", "implementation", "results", "sums"}
LEVELS = {
    "external": {"程序实测", "程序和模型实测", "模型实测", "对话检验", "人物检验",
                 "存档数值", "开发", "单人开发", "仅元数据"},
    "screened": {"仅筛查"},
    "reported": {"仅原报告"},
    "internal": {"内部登记", "内部实测"},
}


def require(test: bool, why: str) -> None:
    if not test:
        raise ValueError(why)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def digest(data: dict) -> str:
    return sha(json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                          allow_nan=False))


def unique(items):
    result = {}
    for key, value in items:
        require(key not in result, f"duplicate JSON key {key}")
        result[key] = value
    return result


def load() -> dict:
    return json.loads(DATA.read_text("utf-8"), object_pairs_hook=unique)


def local(name: str) -> Path:
    """Validate a local Markdown target by metadata only. Never open it here."""
    require(isinstance(name, str) and re.fullmatch(
        r"(?:research|results|experiments|examples)/[a-zA-Z0-9_./-]+\.(?:md|json|py|csv)",
        name), f"invalid local path {name!r}")
    require(all(part not in {"", ".", ".."} for part in name.split("/")),
            f"unsafe path {name!r}")
    p = ROOT / name
    require(p.resolve() == p and p.is_file(), f"missing or redirected {name}")
    return p


def proof_lines(name: str) -> dict[str, str]:
    require(name in ALLOWED_PROOF, f"unapproved evidence path {name}")
    lines = local(name).read_text("utf-8").splitlines()
    return {sha(line.strip()): line.strip() for line in lines if line.strip()}


def check_math(label: str, terms, combine) -> None:
    require(isinstance(terms, list) and len(terms) >= 3 and
            all(type(v) is int and v >= 0 for v in terms), f"invalid integer counts {label}")
    require(terms[0] == combine(terms[1:]), f"inconsistent count {label} {terms}")


def check(data: dict) -> dict:
    require(set(data) == {"schema", "reviewed", "entries"} and
            data["schema"] == "echo.public-register.v1", "unknown schema")
    require(datetime.fromisoformat(data["reviewed"]).tzinfo is not None, "timestamp needs zone")
    entries = data["entries"]
    require(isinstance(entries, list) and entries, "empty register")
    documents, seen, rounds, paths, urls, blocks = {}, set(), set(), set(), set(), set()
    # The introduction and maintenance instructions link to three additional files.
    paths.update({"experiments/register/records.json", "experiments/register/check.py",
                  "research/RELATED_WORK.md"})
    artifacts = json.loads(local(PINS).read_text("utf-8"), object_pairs_hook=unique)
    checked_pins = set()
    calculations = 0
    for row in entries:
        require(isinstance(row, dict) and FIELDS <= row.keys() <= FIELDS | {"products", "pins"},
                "missing or extra fields")
        for field in TEXT_FIELDS:
            text = row[field]
            require(isinstance(text, str) and text.strip() and
                    not re.search(r"[\r\n|<>\[\]]", text), f"invalid {field}")
        key, stage, level = row["id"], row["stage"], row["level"]
        require(re.fullmatch(r"[a-z0-9-]+", key) and key not in seen, f"bad id {key}")
        seen.add(key)
        require(stage in STAGES and level in LEVELS[stage], f"unexpected level {key}")
        for field in ("rounds", "source", "implementation", "results"):
            values = row[field]
            require(isinstance(values, list) and all(isinstance(v, str) for v in values)
                    and len(values) == len(set(values)), f"bad list {key}.{field}")
        require(row["rounds"] and all(re.fullmatch(r"R(?:0[1-9]|1[0-9]|20)[A-Z]?|"
                r"PM[12]|ESConv|F|Legacy|ARC", tag) for tag in row["rounds"]), f"round {key}")
        if stage in {"internal", "external"}:
            rounds.update(row["rounds"])
        require((stage == "internal") == (not row["source"]), f"missing source {key}")
        if level in {"仅筛查", "仅元数据", "内部登记"}:
            require(not row["results"], f"unverified result {key}")
        else:
            require(row["results"], f"missing supporting result {key}")
        if stage == "external" or level == "内部实测":
            require(row["implementation"], f"missing implementation {key}")
        if stage == "screened":
            require(not row["implementation"], f"screening confused with implementation {key}")
        for target in row["implementation"] + row["results"]:
            local(target)
            paths.add(target)
        evidence = row["evidence"]
        require(isinstance(evidence, dict) and evidence, f"missing evidence {key}")
        linked = set(EXTRA_URLS.get(key, ()))
        statements = []
        for file, fingerprints in evidence.items():
            require(isinstance(fingerprints, dict) and fingerprints, f"no anchors {key}")
            if file not in documents:
                documents[file] = proof_lines(file)
            index = documents[file]
            paths.add(file)
            for number, fingerprint in fingerprints.items():
                require(number.isdigit() and int(number) > 0 and fingerprint in index,
                        f"{key} evidence changed near {file} line {number}")
                blocks.add((file, fingerprint))
                statements.append(index[fingerprint])
                linked.update(re.findall(r"\]\((https?://[^)]+)\)", index[fingerprint]))
        # Fixed protocol metadata only. Never open or download any of its referenced files.
        for filename, expected_sha in row.get("pins", {}).items():
            require(filename in artifacts and filename not in checked_pins,
                    f"unknown or duplicate pin {filename}")
            item = artifacts[filename]
            require(re.fullmatch(r"[0-9a-f]{64}", expected_sha)
                    and item["sha256"] == expected_sha and item["bytes"] > 0,
                    f"{key} digest mismatch for {filename}")
            revisions = re.findall(r"/([0-9a-f]{40})/", item["url"])
            require(item["url"] in row["source"] or
                    any(f"/{rev}" in url for rev in revisions for url in row["source"]),
                    f"{key} input from another release {filename}")
            checked_pins.add(filename)
            statements.append(expected_sha)
        # Check each displayed commit prefix / digest against this entry's own evidence.
        for pin in re.findall(r"(?<![0-9a-f])[0-9a-f]{7,64}(?![0-9a-f])", row["version"]):
            require(any(re.search(r"(?<![0-9a-f])" + pin, line) for line in statements),
                    f"{key} version not in evidence {pin}")
        for url in row["source"]:
            parts = urlsplit(url)
            require(parts.scheme == "https" and parts.hostname and parts.netloc == parts.hostname
                    and parts.path.startswith("/") and not re.search(r"[\s<>|()]", url)
                    and url in linked, f"{key} unverifiable URL {url}")
            urls.add(url)
        for category, op in (("sums", sum), ("products", math.prod)):
            equations = row.get(category, {})
            require(isinstance(equations, dict), f"bad counts {key}")
            for label, terms in equations.items():
                check_math(f"{key}/{label}", terms, op)
                calculations += 1
    expected = {f"R{i:02}" for i in range(1, 21)}
    require(checked_pins == set(artifacts), "unregistered protocol pin")
    require(expected <= rounds, f"unrepresented rounds {sorted(expected - rounds)}")
    return {"entries": len(seen), "rounds": len(expected), "local_targets": len(paths),
            "urls": len(urls), "proof_lines": len(blocks), "pins": len(checked_pins),
            "checks": calculations,
            "sha256": digest(data)}


def links(names: list[str], category: str) -> str:
    labels = []
    for i, item in enumerate(names, 1):
        if item.startswith("https://"):
            title = {
                "github.com": "项目", "arxiv.org": "预印本",
                "aclanthology.org": "论文", "doi.org": "DOI",
                "creativecommons.org": "许可", "huggingface.co": "数据",
                "cdn.openai.com": "原件", "openai.com": "说明",
            }.get(urlsplit(item).hostname, "来源")
            target = item
        else:
            title = category
            target = posixpath.relpath(item, "research")
        suffix = str(i) if len(names) > 1 else ""
        labels.append(f"[{title}{suffix}]({target})")
    return " ".join(labels)


def render(data: dict, stats: dict) -> str:
    reviewed = datetime.fromisoformat(data["reviewed"]).strftime("%Y-%m-%d %H:%M")
    rows = data["entries"]
    output = [
        "# 公开数据与证据登记 · R01–R20",
        "",
        f"核验时点为 {reviewed}（上海时间）。[机器表](../experiments/register/records.json)收录 "
        f"{len(rows)} 条记录，按数据版本或评测来源去重。只有正文标出的开发、检验或复算范围有证据。"
        "本次复核既有协议、来源元数据、报告和评测程序，没有打开原语料、留出、用户档案、模型输出或结果文件。"
        "未登记成绩表示本次没有据以确认的报告，不能据此推定后续实验是否发生。",
        "",
        "## 审阅时先分清四个分母",
        "",
        "1. [LoCoMo](EXPERIMENT_REGISTRY.md) 检索用 1,536 题，四类问答用 1,540 题。"
        "1,986 减 1,540 得第 5 类 446 题。旧协议的 444 指只提供 adversarial_answer 的条目，"
        "本次未按原始字段重数。R05 的抽取比较另限两篇、231 题。",
        "2. [ES-MemEval](R09_TEST.md) 的 1,032 是通用编号匹配数。去掉人物错属的五题后，"
        "333 加 694 才是实际评测 1,027。迁移优势来自 566 题的逐题召回，不能移到整题全命中或拒答判断。",
        "3. [HorizonBench](R11.md) 生成 360 人，题表只有 346 个可区分人物。"
        "最初的 260 人计数来自元数据，后续正式检验使用同一批人物。"
        "R10、R11 和 R12 是[偏好变化研究](../experiments/dynamics/SPLIT.md)下的三个来源。",
        "4. [MemPABench](R14P.md) 的 33 次探针只对应一个模拟人物。"
        "[TutorDuel](R18.md) 的 300 次到访只覆盖八个重复模板。固定回放无法测换一种回复后同一用户会怎样反应。",
        "",
        "## 如何使用",
        "",
        "从[原数据表](DATA_SOURCES.md)、[实验登记](EXPERIMENT_REGISTRY.md)、[运行日志](RESEARCH_LOG.md)"
        "与各专题报告交叉核对。文献筛查只收录有明确适用性或授权判断的材料，"
        "其余论文和算法实现另见[文献目录](RELATED_WORK.md)。"
        "同一题库的多轮试验不能累计成新增样本。真实用户长期随访、真实关系改善或医疗有效性均不在这些终点内。",
        "",
        "版本短码对应来源链接中的完整修订号或原报告的指纹。数据许可按各原报告记载，保留作者、出处及改动说明。"
        "CC BY-NC 来源限非商业研究。代码许可不直接扩展到上游材料，授权未核的条目只保留既有审阅边界。"
        "链接指向原作者或项目，未随表分发语料。带“结果”标签的链接可能是只有汇总文字的运行记录。",
        "",
    ]
    for stage, title in STAGES.items():
        selected = [row for row in rows if row["stage"] == stage]
        output.extend([f"## {title}（{len(selected)}）", ""])
        if stage == "external":
            output.extend([
                f"{len(selected)} 项中单列同一批 ESConv 对话上的归档预测以及只核结构的 BenchPreS，不能按行数计算独立外部检验数。"
                "R20 中 EMPATH 是匿名偏好复算，另外三项只登记开发分析。"
                "[R20 版本说明](../experiments/affect_public/README.md)记录了保留旧汇总、"
                "用新版源码再次核对数值的过程。R20 四行最后一项结果链接均为同一份版本核验回执。",
                "",
            ])
        output.extend(["| 资源与来源 | 材料、版本与限制 | 规模和分组 | 复核范围与证据 |",
                       "|---|---|---|---|"])
        for row in selected:
            first = f"**{row['name']}**<br>{' · '.join(row['rounds'])}"
            if row["source"]:
                first += "<br>" + links(row["source"], "来源")
            version = re.sub(r"[0-9a-f]{64}", lambda m: "<code>" + m[0][:32] +
                             "<wbr>" + m[0][32:] + "</code>", row["version"])
            second = "<br>".join([row["material"], version, row["license"]])
            third = "<br>".join([row["scale"], row["split"]])
            anchors = [links(list(row["evidence"]), "依据"),
                       links(row["implementation"], "入口"),
                       links(row["results"], "结果")]
            last = (f"**{row['level']}**　{row['verified']}<br>{row['limit']}<br>"
                    + " · ".join(item for item in anchors if item))
            output.append("| " + " | ".join((first, second, third, last)) + " |")
        output.append("")
    output.extend([
        "## 离线复核与维护",
        "",
        "在项目根目录用 Python 3.10 或更高版本运行以下命令，无第三方依赖。"
        "默认只读。第二条命令只在内存中破坏登记副本以测试检错能力。",
        "",
        "~~~sh",
        "python -I -B -S -X utf8 experiments/register/check.py --check",
        "python -I -B -S -X utf8 experiments/register/test_register.py",
        "~~~",
        "",
        f"本版覆盖 {stats['rounds']} 个编号轮次、{stats['local_targets']} 个本地目标、"
        f"{stats['urls']} 个外部地址、{stats['proof_lines']} 个去重证据段、{stats['checks']} 条数量关系。"
        f"另核 [R20 固定清单](../experiments/affect_public/pins.json)中 {stats['pins']} 个数据或许可文件的登记摘要和版本归属。"
        "除登记表与本页，程序只读白名单中的协议、清单与报告文本。其他本地目标仅核存在性。"
        "上游网址在证据段内逐个核对，另列的 bAbI 论文由书目信息单独核准。"
        "不联网测可达性，不验证上游文件内容，不重算模型分数或法律适用性。",
        "",
        f"机器表的规范 JSON SHA-256 为 <code>{stats['sha256']}</code>。"
        "哈希覆盖完整登记对象，字段按键排序，UTF-8 编码，分隔符无空格。"
        "证据表里的行号用于定位，每个值是对应行去两端空白后的 UTF-8 SHA-256。"
        "移动段落或转换换行符不影响结果。数字等式以数组首项为总数，其余项分别求和或求积。"
        "这些检查识别登记变化，真实性仍需回查来源。",
        "",
        "更新时先复核变更的原报告和许可，手动改机器表的时间、范围、计数及受影响的锚点。"
        "新证据文件须单独审阅并加入 [check.py](../experiments/register/check.py) 的白名单。"
        "最后运行同一脚本并把 --check 换成 --write，只重建本页，再执行两条复核命令。"
        "脚本不会改写原报告、重置旧证据摘要或自动打开新增数据。",
        "",
    ])
    return "\n".join(output)


def verify_report(expected: str, actual: str) -> None:
    require(actual == expected, "PUBLIC_REGISTER.md differs from verified catalog")
    # Includes links in the surrounding prose, in addition to catalog targets.
    for url in re.findall(r"\]\(([^)]+)\)", actual):
        if not url.startswith("https://"):
            local(posixpath.normpath(posixpath.join("research", url)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--write", action="store_true", help="rebuild PUBLIC_REGISTER.md only")
    action.add_argument("--check", action="store_true", help="verify without writing (default)")
    args = parser.parse_args()
    try:
        data = load()
        stats = check(data)
        expected = render(data, stats)
        if args.write:
            require(REPORT.resolve() == REPORT, "refuse redirected report path")
            verify_report(expected, expected)
            REPORT.write_text(expected, "utf-8", newline="\n")
        verify_report(expected, REPORT.read_text("utf-8"))
    except (ValueError, KeyError, TypeError, OSError) as error:
        print(f"FAIL {error}", file=sys.stderr)
        return 1
    print(json.dumps(stats, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
