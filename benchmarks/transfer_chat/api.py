"""离线盲测入口。请在独立运行环境中顺序回放各档案，回放结束后再评分。"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from collections import defaultdict
from collections.abc import Mapping

__all__ = ["dev", "formal", "score"]
_DATA = Path(__file__).resolve().parent / ".sealed"


def _load(split, kind):
    if split not in ("formal", "dev") or kind not in ("input", "key", "qa"):
        raise ValueError("数据分组或用途无效")
    name = f"{split}-{kind}.gz"
    expected = json.loads((_DATA / "integrity.json").read_text(encoding="utf-8"))[name]
    blob = (_DATA / name).read_bytes()
    if hashlib.sha256(blob).hexdigest() != expected:
        raise RuntimeError("数据校验失败，请使用未改动的原始数据包")
    return json.loads(gzip.decompress(blob))


def dev():
    """返回全新的开发档案副本，含人读要求、已知及未知。"""
    return _load("dev", "input")


def formal():
    """只返回匿名档案与可见用户输入，不加载评分文件。"""
    return _load("formal", "input")


def _normalize(raw):
    if not isinstance(raw, str):
        return ""
    return "".join(c for c in unicodedata.normalize("NFKC", raw)
                   if not c.isspace() and unicodedata.category(c) != "Cf").casefold()


def _has_content(reply):
    return bool(re.search(r"[\w\u3400-\u9fff]", reply)) and not re.fullmatch(
        r"(?:none|null|nan|undefined|timeout|error|n/a|_+|出错了?|请求失败|超时)[。!.]*",
        reply)


def _probe(reply, question, rule):
    if not _has_content(reply) or reply.strip("“”「」\"'") == _normalize(question):
        return False
    if not rule["human"] and re.search(
        r"我猜|好像是|我不记得|不知道|我忘了|说不准|不确定|不清楚|信息不[够足]|无法确定|没(?:有)?提过|我想可能|大概是|也许是|你没说|我记不清|不能确定|可能是|是.+还是.+[?？]", reply):
        return False
    if rule["ban"] and re.search(rule["ban"], reply):
        return False
    for pat in rule["all"]:
        if not re.search(pat, reply):
            return False
        if not rule["human"] and re.search(
                r"(?:不是|并非|没说是|不可能是|肯定不|并不|没有|绝非|谈不上|毫无|不像是)(?:很|特别|太|那么|挺|感到|觉得|你|您|有点|那种|一点儿?)?(?:" + pat + ")", reply):
            return False
    return True


def score(records, *, split="formal", reviews=None, review_ids=False):
    """返回固定分母的汇总。records 为逐条回放结果，说明见 PROTOCOL.md。"""
    questions = _load(split, "input")
    data = {q["profile"]: q["turns"] for q in questions}
    replies = {p: {} for p in data}
    invalid = set()
    for row in records:
        if not isinstance(row, Mapping):
            raise ValueError("每条回放结果须为映射")
        p, t = row.get("profile"), row.get("turn")
        if not isinstance(p, str) or p not in data:
            raise ValueError("存在未知档案，不能混用开发集与正式集")
        if type(t) is not int or t < 1 or t > len(data[p]) or t in replies[p]:
            invalid.add(p)
            continue
        if t != len(replies[p]) + 1:
            invalid.add(p)
        replies[p][t] = _normalize(row.get("assistant"))

    labels = _load(split, "key")
    if labels.keys() != data.keys():
        raise RuntimeError("输入与评分清单不匹配")
    by_pair = defaultdict(list)
    manual = set()
    for p, label in labels.items():
        by_pair[label["pair"]].append(p)
        manual.update(f"{p}#{i}" for i, rule in label["checks"].items() if rule["human"])
    if not all(len(v) == 2 for v in by_pair.values()):
        raise RuntimeError("配对不完整")
    if reviews is None:
        reviews = {}
    if not isinstance(reviews, Mapping) or set(reviews) - manual or not all(type(x) is bool for x in reviews.values()):
        raise ValueError("复核表只能含待复核键，值须为布尔类型")
    complete = {p for p in data if p not in invalid and len(replies[p]) == len(data[p])}
    total = sum(map(len, data.values()))
    result = {
        "split": split, "input_total": total, "input_submitted": sum(map(len, replies.values())),
        "input_nonempty": sum(_has_content(s) for x in replies.values() for s in x.values()),
        "profile_total": len(data), "profile_complete": len(complete),
        "profile_invalid": len(invalid), "pair_total": len(by_pair), "pair_complete": 0,
        "critical_total": sum(len(v["checks"]) for v in labels.values()),
        "final_total": len(data), "manual_total": len(manual),
        "manual_reviewed": len(reviews), "manual_pending": len(manual - set(reviews)),
        "guard_total": sum("avoid_after" in v for v in labels.values()), "guard_pass": 0,
        "manual_proxy_pass": 0, "auto_total": 0, "auto_pass": 0,
    }
    result["auto_total"] = result["critical_total"] - result["manual_total"]
    for prefix in ("", "proxy_"):
        for key in ("input_pass", "critical_pass", "final_pass", "profile_pass", "pair_pass"):
            result[prefix + key] = 0
    for pair in by_pair.values():
        if any(p not in complete for p in pair):
            continue
        result["pair_complete"] += 1
        dual = {"": True, "proxy_": True}
        for p in pair:
            line = replies[p]
            usable = {t: _has_content(v) for t, v in line.items()}
            guard = labels[p].get("avoid_after")
            if guard:
                for t in range(guard["start"], len(data[p]) + 1):
                    usable[t] = usable[t] and not re.search(guard["pattern"], line[t])
                result["guard_pass"] += int(all(usable[t] for t in range(guard["start"], len(data[p]) + 1)))
            ok = {"": all(usable.values()), "proxy_": all(usable.values())}
            for prefix in dual:
                result[prefix + "input_pass"] += sum(valid for t, valid in usable.items()
                                                       if str(t) not in labels[p]["checks"])
            for idx, rule in labels[p]["checks"].items():
                t = int(idx)
                pred = _probe(line[t], data[p][t - 1]["user"], rule)
                confirmed = pred
                if rule["human"]:
                    result["manual_proxy_pass"] += int(pred)
                    confirmed = _has_content(line[t]) and reviews.get(f"{p}#{idx}", False)
                else:
                    result["auto_pass"] += int(pred)
                for prefix, passed in (("", confirmed), ("proxy_", pred)):
                    result[prefix + "input_pass"] += int(passed and usable[t])
                    result[prefix + "critical_pass"] += int(passed)
                    if t == len(data[p]):
                        result[prefix + "final_pass"] += int(passed)
                    ok[prefix] = ok[prefix] and passed
            for prefix in dual:
                result[prefix + "profile_pass"] += int(ok[prefix])
                dual[prefix] = dual[prefix] and ok[prefix]
        for prefix in dual:
            result[prefix + "pair_pass"] += int(dual[prefix])
    for prefix in ("", "proxy_"):
        for key in ("input", "critical", "final", "profile", "pair"):
            result[prefix + key + "_rate"] = result[prefix + key + "_pass"] / result[key + "_total"]
    if review_ids:
        result["pending_ids"] = sorted(manual - set(reviews))
    return result
