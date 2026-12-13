"""Check the hand-written evidence catalogue and regenerate the Chinese comparison index.

No network or third-party packages. This verifies structure, revisions, relationships
and rendering, not the truth of a claim or the present availability of a URL.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "papers.jsonl"
INDEX = HERE.parent / "RELATED_WORK.md"
MARK = "<!-- rendered by research/literature/catalog.py from papers.jsonl -->"
DOMAINS = {
    "a": "长期记忆系统和结构演化",
    "b": "跨会话基准和时间有效性",
    "c": "选择性提及、失效与撤回",
    "d": "自适应检索和证据效用",
    "e": "个性化支持与情绪轨迹",
    "f": "评测偏差、关系发展与风险",
    "g": "证据组合、反事实与决策理论",
}
CORE = set("amem memevolve longlive supportplay esconv memgpt ga memorybank mem0 zep longmem locomo".split())
HOSTS = {"aclanthology.org", "arxiv.org", "doi.org", "openreview.net", "proceedings.neurips.cc",
         "proceedings.mlr.press", "dblp.org", "hlt.hitsz.edu.cn", "digitalcommons.law.uw.edu"}
EXPECTED = set("id title authors year status venue source doi read version note artifacts checked domain "
               "locator question mechanism assumption evaluation result limitation next".split())
STATUS = {"published": "论文集或期刊", "workshop": "工作坊", "preprint": "预印本"}
LABEL = {
    "amem": "NeurIPS", "memevolve": "ICML", "supportplay": "WWW Companion 演示",
    "ga": "UIST", "memorybank": "AAAI", "mem0": "ECAI", "longmem": "ICLR",
    "persona": "COLM", "esmem": "WWW", "moment": "ICMI", "rag": "NeurIPS",
    "yager": "Information Sciences", "selectnet": "ICML", "shapley": "ICML",
    "squad2": "ACL", "critical": "REALM 工作坊", "nissen": "Washington Law Review",
}


def require(test, failure):
    if not test:
        raise ValueError(str(failure))


def unique_object(values):
    obj = dict(values)
    require(len(obj) == len(values), "Duplicate JSON key")
    return obj


def check_url(url, artifact=False):
    parsed = urlparse(url)
    hosts = HOSTS if not artifact else {"github.com", "huggingface.co", "doi.org"}
    require(parsed.scheme == "https" and parsed.netloc in hosts and parsed.path.startswith("/"), url)
    require(not re.search(r"\s|[<>\\]", url), url)
    if parsed.netloc == "github.com":
        require(re.search(r"/(?:tree|blob|commit)/[a-f0-9]{40}(?:/|$)", parsed.path), url)
    if parsed.netloc == "huggingface.co":
        require(re.search(r"/datasets/.+/tree/[a-f0-9]{40}$", parsed.path), url)


def read(source=SOURCE):
    rows = []
    for line_no, line in enumerate(source.read_text(encoding="utf8").splitlines(), 1):
        obj = json.loads(line, object_pairs_hook=unique_object)
        require(obj.keys() == EXPECTED, (line_no, obj.keys() ^ EXPECTED))
        key = obj["id"]
        require(re.fullmatch("[a-z0-9]+", key), key)
        require(obj["domain"] in DOMAINS and obj["status"] in STATUS, key)
        require(1900 <= obj["year"] <= date.fromisoformat(obj["checked"]).year, key)
        require(isinstance(obj["authors"], list) and obj["authors"] and
                all(isinstance(name, str) and name.strip() for name in obj["authors"]), key)
        require(isinstance(obj["artifacts"], list) and len(set(obj["artifacts"])) == len(obj["artifacts"]), key)
        for attr in EXPECTED - {"authors", "year", "artifacts", "note", "doi"}:
            val = obj[attr]
            require(isinstance(val, str) and val and val == val.strip(), (key, attr))
        require(not any(flag in line for flag in ("†", "【", "】", "Internal Error ()", "turn0search",
                                                "example.com", "\ufffd", "TODO", "TBD")), key)
        check_url(obj["source"])
        check_url(obj["read"])
        for url in obj["artifacts"]:
            check_url(url, True)
        if obj["doi"]:
            require(re.fullmatch(r"10\.\d+/[^\s]+", obj["doi"]), key)
        if obj["source"].startswith("https://aclanthology.org/"):
            require(obj["source"].rstrip("/").split("/")[-1] == obj["version"], key)
            require(obj["doi"] and obj["doi"].endswith(obj["version"]), key)
        if obj["source"].startswith("https://doi.org/"):
            require(obj["doi"] and obj["source"] == "https://doi.org/" + obj["doi"], key)
        if obj["read"].startswith("https://arxiv.org"):
            reference = obj["read"].split("/")[-1]
            require(re.fullmatch(r"\d{4}\.\d{5}v\d+", reference), key)
            require(obj["version"] == "arXiv:" + reference, key)
        if obj["status"] == "preprint":
            require(obj["read"] == obj["source"] and obj["venue"] == "arXiv", key)
        rows.append(obj)
    for field in ("id", "title", "source", "read", "doi"):
        repeated = [key for key, n in Counter(x[field] for x in rows if x[field]).items() if n > 1]
        require(not repeated, (field, repeated))
    require(CORE.issubset({x["id"] for x in rows}), "Missing requested source")
    return rows


def venue(row):
    if row["id"] in LABEL:
        return LABEL[row["id"]]
    code = row["version"]
    if code.startswith("arXiv:"):
        return "arXiv v" + code.rsplit("v", 1)[1]
    if "findings-" in code:
        return code.split("findings-")[1].split(".")[0].upper() + " Findings"
    section = code.split(".")[1]
    return {"acl-long": "ACL", "acl-short": "ACL 短文", "aacl-long": "IJCNLP-AACL",
            "emnlp-main": "EMNLP", "naacl-main": "NAACL", "ijcnlp-short": "IJCNLP-AACL 短文",
            "eacl-long": "EACL", "conll-main": "CoNLL"}.get(section, row["venue"])


def render(rows):
    status = Counter(x["status"] for x in rows)
    docs = sum(bool(r["artifacts"]) for r in rows)
    stamp = hashlib.sha256(SOURCE.read_text(encoding="utf8").encode()).hexdigest()
    lines = [
        MARK, "# 相关工作比较矩阵", "",
        f"收录 {len(rows)} 项，其中 {status['published']} 项有期刊、会议或演示论文集记录，"
        f"{status['workshop']} 项有工作坊论文集记录，{status['preprint']} 项按阅读的预印本列出。"
        f"共 {docs} 项附固定版本代码或数据。预印本状态只表示此处采用的证据，未断言它没有其他出版版本。", "",
        "阅读顺序建议从[研究综述](LITERATURE_REVIEW.md)进入，再按问题查表。"
        "第一列链接对应出版记录或核对过的预印本，另有阅读版本时以“读本”链接。"
        "作者行只列首位，完整作者、理论前提、定位和适用条件保存在[逐行 JSON](literature/papers.jsonl)。"
        "表中的发现均依所列文献或作者档案，右栏是本项目的设计判断，不能作为完成复现的证明。", "",
        "本地验证见 [MemFSM 缓存审计](literature/VALIDMEM_AUDIT.md)、"
        "[PersonaMem 对照](../experiments/personamem/README.md)、"
        "[ES-MemEval 合成子集](../experiments/esmemeval/README.md)、"
        "[检索分数反例](literature/esmemeval/QPP_RESULTS.md) 和 [R04 公式核对](literature/R04_PRIOR_ART.md)。", "",
    ]
    for group, heading in DOMAINS.items():
        subset = [r for r in rows if r["domain"] == group]
        lines.extend([f"## {heading}（{len(subset)}）", "",
                      "| 工作与版本 | 核心机制 | 作者实验或材料所示 | 局限及可检验的对照 |",
                      "|---|---|---|---|"])
        for row in sorted(subset, key=lambda r: (r["id"] not in CORE, -r["year"], r["title"].casefold())):
            who = row["authors"][0] + (" 等" if len(row["authors"]) > 1 else "")
            item = f"[{row['title']}]({row['source']})<br>{who} · {row['year']} · {venue(row)}"
            if row["source"] != row["read"]:
                item += f" · [读本]({row['read']})"
            for i, url in enumerate(row["artifacts"], 1):
                item += f" · [材料{i}]({url})"
            cols = [item, row["mechanism"], row["evaluation"] + row["result"], row["limitation"] + row["next"]]
            lines.append("| " + " | ".join(v.replace("|", r"\|") for v in cols) + " |")
        lines.append("")
    lines += ["## 更新方法", "",
              "先在 JSONL 记录首发、改版或撤回情况，审核新条目的出处、作者、日期、结果和代码版本。"
              "在仓库根目录运行下列命令重建矩阵并复核。默认检查不访问外网，也不替代人工核实论文内容。", "",
              "~~~sh", "python research/literature/catalog.py --write", "python research/literature/catalog.py",
              "~~~", "", f"数据摘要为 SHA-256（LF） \x60{stamp}\x60。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate the controlled comparison index")
    args = parser.parse_args()
    rows = read()
    out = render(rows)
    if args.write:
        if INDEX.exists():
            require(INDEX.read_text(encoding="utf8").startswith(MARK), "Unmanaged comparison index")
        INDEX.write_text(out, encoding="utf8", newline="\n")
    require(INDEX.read_text(encoding="utf8") == out, "Index is out of date. Run with --write.")
    print(len(rows), "verified metadata records", dict(Counter(x["status"] for x in rows)),
          "versioned resource links", sum(len(x["artifacts"]) for x in rows))


if __name__ == "__main__":
    main()
