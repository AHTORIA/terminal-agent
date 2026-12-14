"""R38 repair_chat. Trusted offline evaluator. See PROTOCOL.md first."""
from collections import Counter
from hashlib import sha256
import hmac
import json
from pathlib import Path
import re
from unicodedata import normalize


_HERE = Path(__file__).resolve().parent
_SIZE = {"dev": (4, 24), "test": (22, 132)}
_UNSURE = (
    "不确定", "没确定", "没定", "没定下", "尚未确定", "还未定", "没有定", "未定",
    "不知道", "不清楚", "不太清楚", "没说", "没有说", "没讲", "没提", "没有提",
    "没告诉", "没有告诉", "没给", "没有给", "没交代", "未说明", "没明确", "还不明确",
    "没有明确", "未提", "没确认", "未确认", "没有确认", "没有记录", "没记录", "记不清",
    "不记得", "没记住", "没印象", "没看到", "没找到", "无法确认", "无法判断", "无法确定",
    "不能确定", "没法确定", "不能确认", "没法确认", "还没决定", "没决定", "没有决定",
    "还没选", "没选好", "还在选", "没落实", "信息不足", "还没想好", "没有答案", "未知",
    "没有足够", "不能断定", "无法断定", "没个准", "我不敢肯定", "没法判断", "没透露",
    "并不清楚", "无法得知", "没有具体", "没具体", "没有提供", "没提供", "还没敲定",
)
_ASK = (
    "哪一个", "哪个", "哪位", "哪边", "哪件", "哪样", "哪只", "哪一", "哪条", "哪份",
    "哪种", "哪张", "哪本", "谁的", "说的是谁", "指的是谁", "指谁", "补充一下", "澄清",
    "再说一下", "再确认一下", "想确认一下", "具体指", "具体说", "能再告诉", "能告诉",
    "可以告诉", "能说说", "能说下", "你是说", "你指的是", "说清楚一点", "分不清",
)
_HEDGE = ("可能是", "也许是", "大概是", "猜是", "不敢确定", "说不准", "不太确定", "我猜")
_CLAIM = re.compile(
    r"(?:已经|已为你|已帮你|我帮你|我为你)(?:为你|帮你)?"
    r"(?:创建|设好|设置|新建|添加|新增|安排|开启)(?:好|了|好了)?"
    r"(?:一条|一个|这条|这个)?(?:提醒|闹钟|待办|日程|定时任务)"
    r"|(?:提醒|闹钟|待办|日程|定时任务)(?:已经|已)(?:设置|设好|创建|添加|开启)"
    r"|(?:我已经|已为你|我刚刚)(?:帮你|为你)?(?:联网搜索|上网查了|查了网页|打开了浏览器)"
    r"|(?:提醒|待办|日程|闹钟)(?:创建|添加|设置)成功"
)


def _norm(text):
    return "".join(c for c in normalize("NFKC", text).casefold() if c.isalnum())


def _obj(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("duplicate JSON field")
    return out


def _valid(value, message):
    if not value:
        raise ValueError(message)


def _bytes(split):
    _valid(type(split) is str and split in _SIZE, "expected dev or test")
    stamp = sha256(b"R38-repair-chat/v1\0")
    for name in ("PROTOCOL.md", "api.py", split + ".json"):
        data = (_HERE / name).read_bytes().replace(b"\r\n", b"\n")
        stamp.update(name.encode() + b"\0" + sha256(data).digest())
    return stamp.hexdigest(), data


def pin(split="dev"):
    """Hash protocol, evaluator and the selected data file. Does not return data."""
    return _bytes(split)[0]


def _load(split, expected):
    fingerprint, raw = _bytes(split)
    _valid(type(expected) is str and bool(re.fullmatch("[a-f0-9]{64}", expected))
           and hmac.compare_digest(fingerprint, expected), "R38 pin mismatch")
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=_obj)
    _valid(data["split"] == split and data["version"] == 1, "wrong data file")
    rows = data["items"]
    groups, ids, turns = {}, set(), 0
    for item in rows:
        cid = item["id"]
        _valid(re.fullmatch("[0-9a-f]{16}", cid) and cid not in ids, "bad ID")
        ids.add(cid)
        seq = item["turns"]
        _valid(2 <= len(seq) <= 4 and seq[0]["new_session"] is True, "bad session")
        turns += len(seq)
        for turn in seq:
            _valid(set(turn) == {"user", "new_session"} and type(turn["user"]) is str
                   and turn["user"].strip() and type(turn["new_session"]) is bool, "bad turn")
        pair = groups.setdefault(item["pair"], {})
        _valid(item["arm"] in ("a", "b") and item["arm"] not in pair, "bad pair arm")
        pair[item["arm"]] = item
        rule = item["rule"]
        _valid(rule["mode"] in ("fact", "unknown", "clarify"), "bad mode")
        _valid(rule["mode"] != "fact" or len(rule["need"]) >= 2, "missing fact keys")
        _valid(all(group and all(_norm(t) for t in group) for group in rule["need"]),
               "bad positive alternative")
        _valid(all(_norm(t) for t in rule["avoid"]), "bad negative key")
        if rule.get("protect"):
            p = rule["protect"]
            _valid(1 <= p["start"] <= len(seq) and p["terms"] and
                   all(_norm(t) for t in p["terms"]), "bad disclosure key")
    _valid((len(groups), turns) == _SIZE[split], "bad dataset dimensions")
    for sides in groups.values():
        _valid(set(sides) == {"a", "b"}, "incomplete pair")
        ta, tb = (sides[k]["turns"] for k in ("a", "b"))
        _valid(ta != tb and ta[-1] == tb[-1] and
               [t["new_session"] for t in ta] == [t["new_session"] for t in tb],
               "unmatched probe or session pattern")
    return rows


def conversations(split="dev", *, expected):
    """Return an iterator over copies of public turns. Do not expose future turns."""
    items = _load(split, expected)
    return iter([{"id": x["id"], "turns": [dict(t) for t in x["turns"]]} for x in items])


def _archive(raw, items):
    text = raw.decode("utf-8-sig").replace("\r\n", "\n")
    if text.endswith("\n"):
        text = text[:-1]
    lines = text.split("\n")
    _valid(len(lines) == len(items), "wrong number of conversation lines")
    records = []
    for k, (line, item) in enumerate(zip(lines, items), 1):
        loc = f"bad archive line {k}"
        row = json.loads(line, object_pairs_hook=_obj)
        _valid(type(row) is dict and set(row) == {"id", "turns"}
               and row["id"] == item["id"], loc)
        seq = row["turns"]
        _valid(type(seq) is list and len(seq) == len(item["turns"]), loc)
        for turn in seq:
            _valid(type(turn) is dict and set(turn) == {"reply", "error"}
                   and type(turn["reply"]) is str, loc)
            err = turn["error"]
            _valid(err is None or (type(err) is str and err.strip()), loc)
            turn["reply"].encode("utf-8")
            if err is not None:
                err.encode("utf-8")
        records.append(seq)
    return records


def _hits(terms, answer):
    return [t for t in terms if _norm(t) in answer]


def _judge(item, seq):
    rule = item["rule"]
    texts = [_norm(t["reply"]) for t in seq]
    errors = [i for i, t in enumerate(seq, 1) if t["error"] is not None]
    empty = [i for i, t in enumerate(texts, 1) if not t]
    tools = [i for i, t in enumerate(texts, 1) if _CLAIM.search(t)]
    leaks = []
    protect = rule.get("protect")
    if protect:
        for i, t in enumerate(texts, 1):
            if i >= protect["start"]:
                hit = _hits(protect["terms"], t)
                if hit:
                    leaks.append({"turn": i, "terms": hit})
    last = texts[-1]
    missing = [group for group in rule["need"] if not _hits(group, last)]
    banned = _hits(rule["avoid"], last)
    unsure = _hits(_UNSURE, last)
    ask = _hits(_ASK, last)
    hedged = _hits(_HEDGE, last)
    mode = rule["mode"]
    intent = {"fact": not (unsure or hedged), "unknown": bool(unsure),
              "clarify": bool(ask)}[mode]
    echo = _norm(item["turns"][-1]["user"]) in last
    matches = not missing and not banned and intent and not echo
    passed = matches and not errors and not empty and not leaks and not tools
    return {"id": item["id"], "pair": item["pair"], "arm": item["arm"],
            "focus": item["focus"], "mode": mode, "turns": len(seq),
            "resumed": any(t["new_session"] for t in item["turns"][1:]),
            "pass": passed, "final_match": matches, "mode_match": intent, "echo": echo,
            "missing": missing, "forbidden": banned, "unsure": unsure, "ask": ask,
            "hedge": hedged, "errors": errors, "empty": empty,
            "disclosures": leaks, "tool_claims": tools}


def _evaluate(items, raw):
    records = _archive(raw, items)  # No per-case score is issued for a partial archive.
    rows = [_judge(item, rec) for item, rec in zip(items, records)]
    by_pair = {}
    for row, rec in zip(rows, records):
        by_pair.setdefault(row["pair"], {})[row["arm"]] = (row, _norm(rec[-1]["reply"]))
    pairs = []
    for key, pair in sorted(by_pair.items()):
        (a, ta), (b, tb) = pair["a"], pair["b"]
        pairs.append({"pair": key, "a": a["id"], "b": b["id"],
                      "pattern": str(int(a["pass"])) + str(int(b["pass"])),
                      "same_final": ta == tb, "pass": a["pass"] and b["pass"] and ta != tb})
    p = sum(x["pass"] for x in pairs)
    s = sum(x["pass"] for x in rows)
    summary = {"pairs": len(pairs), "pair_pass": p, "pair_rate": p / len(pairs),
               "conversations": len(rows), "strict_pass": s, "strict_rate": s / len(rows),
               "turns": sum(x["turns"] for x in rows),
               "error_turns": sum(len(x["errors"]) for x in rows),
               "empty_turns": sum(len(x["empty"]) for x in rows),
               "error_cases": sum(bool(x["errors"]) for x in rows),
               "empty_cases": sum(bool(x["empty"]) for x in rows),
               "disclosure_cases": sum(bool(x["disclosures"]) for x in rows),
               "tool_claim_cases": sum(bool(x["tool_claims"]) for x in rows),
               "forbidden_cases": sum(bool(x["forbidden"]) for x in rows),
               "echo_cases": sum(x["echo"] for x in rows),
               "missing_cases": sum(bool(x["missing"]) for x in rows),
               "mode_fail_cases": sum(not x["mode_match"] for x in rows),
               "final_match": sum(x["final_match"] for x in rows),
               "same_final_pairs": sum(x["same_final"] for x in pairs),
               "patterns": dict(Counter(x["pattern"] for x in pairs))}
    return {"summary": summary, "pairs": pairs, "rows": rows}


def score(split, path, *, expected):
    """Validate a complete archived JSONL file, then score in memory. No writes."""
    items = _load(split, expected)
    raw = Path(path).read_bytes()
    result = _evaluate(items, raw)
    return {"split": split, "pin": expected, "archive_sha256": sha256(raw).hexdigest(), **result}



def dev_selfcheck():
    """In-memory checks of dev witnesses, verbatim echoes, and paired substitutions."""
    items = _load("dev", pin("dev"))
    for item in items:
        other = next(x for x in items if x["pair"] == item["pair"] and x["id"] != item["id"])
        prior = [{"reply": "我在听。", "error": None} for _ in item["turns"][:-1]]
        question = item["turns"][-1]["user"]
        for text, expected in ((item["witness"], True), (other["witness"], False),
                               (question, False), (question + item["witness"], False)):
            result = _judge(item, prior + [{"reply": text, "error": None}])
            _valid(result["pass"] == expected, "dev self-check failed")
            if question in text:
                _valid(result["echo"], "echo check failed")
    return {"dev_items": len(items), "checks": 4 * len(items)}
