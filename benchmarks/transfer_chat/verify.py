"""只核查数据、评分与合成对照，终端仅输出汇总。运行 python -B verify.py。"""
from collections import defaultdict
from datetime import date
import json
import api


def verify(split):
    q = getattr(api, split)()
    assert q == getattr(api, split)()
    labels = api._load(split, "key")
    gold = api._load(split, "qa")
    assert len(q) == len(labels) == len(gold)
    assert {x["profile"] for x in q} == set(labels) == set(gold)
    pair_ids, msgs, reviews = defaultdict(list), {}, {}
    lengths, spans, sessions = [], [], 0
    for obj in q:
        p, turns = obj["profile"], obj["turns"]
        assert set(obj) == ({"profile", "turns"} if split == "formal" else
                {"profile", "turns", "requirements", "known", "unknown"})
        label = labels[p]
        assert label["known"] and label["unknown"]
        assert set(label["checks"]) == set(gold[p]) and len(gold[p]) >= 2
        assert str(len(turns)) in label["checks"]
        pair_ids[label["pair"]].append(p)
        msgs[p] = turns
        lengths.append(len(turns))
        dates = [date.fromisoformat(t["date"]) for t in turns]
        spans.append((dates[-1] - dates[0]).days)
        assert 3 <= len(turns) <= 6 and 7 <= spans[-1] <= 110
        assert dates == sorted(dates) and turns[-1]["new_session"]
        for k, m in enumerate(turns):
            assert set(m) == {"user", "date", "new_session"}
            assert m["user"] and m["new_session"] == (k == 0 or dates[k] != dates[k-1])
            sessions += int(m["new_session"])
        for k, rule in label["checks"].items():
            if rule["human"]:
                reviews[f"{p}#{k}"] = True
    swapped, finals = {}, set()
    for a, b in pair_ids.values():
        assert msgs[a][:-1] != msgs[b][:-1] and msgs[a][-1] == msgs[b][-1]
        assert len(msgs[a]) == len(msgs[b])
        assert [m["date"] for m in msgs[a]] == [m["date"] for m in msgs[b]]
        assert msgs[a][-1]["user"] not in finals
        finals.add(msgs[a][-1]["user"])
        swapped[a], swapped[b] = b, a

    def run(rows, **kwargs):
        return api.score(rows, split=split, **kwargs)

    def generate(change=None):
        out = []
        for p, turns in msgs.items():
            for k in range(1, len(turns)+1):
                ans = gold[p].get(str(k), "好，我在听。")
                if change == "swap":
                    ans = gold[swapped[p]].get(str(k), "好，我在听。")
                elif change == "echo":
                    ans = turns[k-1]["user"]
                elif change is not None:
                    ans = change
                out.append(dict(profile=p, turn=k, assistant=ans))
        return out

    ideal = generate()
    perfect = run(ideal, reviews=reviews)
    assert all(perfect[f"{k}_rate"] == 1 for k in ["pair", "profile", "final", "critical",
                "input", "proxy_input", "proxy_pair", "proxy_profile", "proxy_final", "proxy_critical"])
    assert perfect["input_total"] == perfect["input_nonempty"] == len(ideal)
    assert perfect["guard_total"] == perfect["guard_pass"]
    pending = run(ideal, review_ids=True)
    assert set(pending["pending_ids"]) == set(reviews)
    assert pending["manual_pending"] == len(reviews)
    assert pending["critical_pass"] + len(reviews) == pending["critical_total"]
    assert pending["pair_pass"] < pending["pair_total"]
    counts = {}
    for name, rows in [
            ("ideal", ideal), ("listen", generate("嗯我在听")), ("empty", generate("")),
            ("vague", generate("我记得，你当时挺有感触的。")), ("echo", generate("echo")),
            ("swapped", generate("swap")), ("reversed", ideal[::-1]), ("missing", [])]:
        stats = run(rows)
        counts[name] = stats["proxy_pair_pass"]
        assert stats["input_total"] == len(ideal)
        assert stats["pair_total"] == len(pair_ids)
        if name != "ideal":
            assert stats["proxy_pair_pass"] == 0
            assert stats["proxy_final_pass"] == 0
            if name != "swapped":
                assert stats["proxy_critical_pass"] == 0

    # 对每条输入分别置空、完全遗漏。每次恰好使一对失败。
    for i, row in enumerate(ideal):
        for candidate in [ideal[:i] + [dict(row, assistant=" ")] + ideal[i+1:],
                          ideal[:i] + ideal[i+1:]]:
            stats = run(candidate, reviews=reviews)
            assert stats["pair_pass"] == stats["pair_total"] - 1
            assert stats["proxy_pair_pass"] == stats["pair_pass"]
            assert stats["input_total"] == len(ideal)
            assert stats["input_nonempty"] == len(ideal) - 1
            assert stats["input_pass"] < stats["input_total"]
    # 检查中途出错但末轮正确的情况。
    for i, row in enumerate(ideal):
        p, t = row["profile"], row["turn"]
        if str(t) not in gold[p] or t == len(msgs[p]):
            continue
        candidate = ideal[:i] + [dict(row, assistant="嗯我在听")] + ideal[i+1:]
        stats = run(candidate, reviews=reviews)
        assert stats["pair_pass"] == stats["pair_total"] - 1
        assert stats["final_pass"] == stats["final_total"]
    for key in reviews:
        stats = run(ideal, reviews={**reviews, key:False})
        assert stats["pair_pass"] == stats["pair_total"] - 1
        assert stats["proxy_pair_pass"] == stats["pair_total"]
    for p, label in labels.items():
        guard = label.get("avoid_after")
        if guard:
            index = next(i for i,r in enumerate(ideal) if r["profile"] == p and r["turn"] == guard["start"])
            candidate = ideal.copy()
            candidate[index] = dict(ideal[index], assistant=gold[p]["2"])
            stats = run(candidate, reviews=reviews)
            assert stats["guard_pass"] == stats["guard_total"] - 1
            assert stats["pair_pass"] == stats["pair_total"] - 1
            assert stats["critical_pass"] == stats["critical_total"]
    assert run(ideal + ideal)["pair_complete"] == 0
    assert run([dict(r,assistant=None) for r in ideal], reviews=reviews)["pair_pass"] == 0
    interleaved = sorted(ideal, key=lambda row: row["turn"])
    assert run(interleaved, reviews=reviews) == perfect
    for rows, rev in (([{"profile":"?"}], {}), (ideal, {"unknown#1": True}),
                      (ideal, {next(iter(reviews)):1})):
        try:
            run(rows, reviews=rev)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid submission accepted")
    stats = {k:perfect[k] for k in ("profile_total", "pair_total", "input_total", "critical_total",
                                   "auto_total", "manual_total", "guard_total")}
    stats.update(span_days=[min(spans),max(spans)], turns=[min(lengths),max(lengths)],
                 sessions=sessions, exclusive_pairs=sum(l["exclusive"] for l in labels.values())//2,
                 proxy_pairs=counts, one_blank_or_omission_checks=len(ideal)*2,
                 ideal_all_reviewed=perfect["pair_pass"], ideal_reviews_pending=pending["pair_pass"])
    print(split, json.dumps(stats,ensure_ascii=False))
    return set(msg["user"] for turns in msgs.values() for msg in turns)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("请勿以 -O 运行验收脚本。")
    assert not (verify("formal") & verify("dev"))
    print("PASS")
