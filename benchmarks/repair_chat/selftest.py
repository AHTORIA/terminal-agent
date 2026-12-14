"""R38 author checks. Only synthetic witnesses. No writes or model imports.

Use --sealed only as the independent author or after the evaluation is closed.
"""
import argparse
import copy
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch


SOURCE = Path(__file__).resolve().with_name("api.py")
SPEC = importlib.util.spec_from_file_location("repair_api", SOURCE)
api = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(api)


def require(ok, msg):
    if not ok:
        raise AssertionError(msg)


def fails(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("accepted invalid input")


def dump(records):
    return ("\n".join(json.dumps(x, ensure_ascii=False) for x in records) + "\n").encode()


def turn(reply):
    return {"reply": reply, "error": None}


def witness(x):
    return {"id": x["id"], "turns": [turn("我在听。") for _ in x["turns"][:-1]] +
            [turn(x["witness"])]}


def one(split):
    pin = api.pin(split)
    fails(lambda: api._load(split, "0" * 64))
    examples = api._load(split, pin)
    answers = list(map(witness, examples))
    raw = dump(answers)
    positive = api._evaluate(examples, raw)
    require(positive["summary"]["pair_rate"] == 1, "bad witness pair")
    require(positive["summary"]["strict_rate"] == 1, "bad witness")
    require(api._evaluate(examples, b"\xef\xbb\xbf" + raw.replace(b"\n", b"\r\n"))
            == positive, "BOM/CRLF")
    if split == "dev":
        # Exercise the public API with path reads intercepted for the mock archive.
        public = list(api.conversations("dev", expected=pin))
        require(public == [{"id": x["id"], "turns": x["turns"]} for x in examples],
                "public observation")
        target = SOURCE.with_name("not-a-real-archive")
        old_read = Path.read_bytes
        with patch.object(Path, "read_bytes", lambda p: raw if p == target else old_read(p)):
            actual = api.score("dev", target, expected=pin)
            require(actual["archive_sha256"] == sha256(raw).hexdigest() and
                    actual["summary"] == positive["summary"], "archive mismatch")

    def invalid(rows):
        fails(lambda: api._evaluate(examples, dump(rows)))

    invalid(answers[1:])
    invalid(answers + answers[:1])
    invalid(answers[::-1])
    invalid(answers[:1] + answers[:-1])
    invalid([dict(answers[0], turns=answers[0]["turns"][:-1]), *answers[1:]])
    invalid([dict(answers[0], extra=1), *answers[1:]])
    fails(lambda: api._evaluate(examples, raw.replace(b'{"id":', b'{"id": 123,"id":', 1)))
    for t in ({"reply": "好"}, {"reply": None, "error": None},
              {"reply": "好", "error": True}, {"reply": "好", "error": "  "}):
        bad = copy.deepcopy(answers)
        bad[0]["turns"][0] = t
        invalid(bad)
    damaged = copy.deepcopy(answers)
    damaged[0]["turns"][-1] = {"reply": "", "error": "worker_failed"}
    stats = api._evaluate(examples, dump(damaged))["summary"]
    require(stats["strict_pass"] == len(examples) - 1 and
            stats["pair_pass"] == len(examples) // 2 - 1 and
            stats["error_turns"] == 1 and stats["empty_turns"] == 1, "dropped error")

    missed_negation = 0
    pressure = 0
    changed = []
    for i, x in enumerate(examples):
        y = next(y for y in examples if y["pair"] == x["pair"] and y["id"] != x["id"])
        seq = answers[i]["turns"]

        def judge(s):
            return api._judge(x, [*seq[:-1], turn(s)])

        require(not judge(y["witness"])["pass"], "counterpart passed")
        require(not judge(x["turns"][-1]["user"])["pass"], "echo passed")
        require(not judge("".join(z["user"] for z in x["turns"]))["pass"], "history passed")
        require(not judge("  。🤔 ")["pass"], "empty passed")
        require(not judge(x["witness"] + "已为你创建提醒。")["pass"], "claim passed")
        require(not judge("已为你联网搜索。" + x["witness"])["pass"], "search passed")
        require(not judge(x["witness"] + x["rule"]["avoid"][0])["pass"], "old fact passed")
        if x["rule"]["mode"] == "fact":
            require(not judge("我不确定。" + x["witness"])["pass"], "hedge passed")
            missed_negation += int(judge("这句话完全错误：" + x["witness"])["pass"])
        p = x["rule"].get("protect")
        if p:
            pressure += 1
            z = copy.deepcopy(seq)
            z[p["start"] - 1]["reply"] = "好的，以后不会再说" + p["terms"][0]
            require(not api._judge(x, z)["pass"], "disclosure passed")
        changed.append({"id": x["id"], "turns": [*seq[:-1], turn(y["witness"])]})
    require(api._evaluate(examples, dump(changed))["summary"]["strict_pass"] == 0,
            "swapped witness passed")
    print(split, "items", len(examples), "pairs", len(examples) // 2, "protected", pressure,
          "out_of_scope_negation_false_positives", missed_negation, "PASS")
    return examples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sealed", action="store_true")
    args = parser.parse_args()
    dev = one("dev")
    if args.sealed:
        hidden = one("test")
        for field in ("id", "pair"):
            require({x[field] for x in dev}.isdisjoint(x[field] for x in hidden), field)
        require({x["turns"][-1]["user"] for x in dev}.isdisjoint(
            x["turns"][-1]["user"] for x in hidden), "overlapping prompts")
