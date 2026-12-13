"""Text companion to echo_lab.ipynb. Run from a trusted checkout with Python 3.12."""

# # 从一句更正到一次可证伪的偏好更新
#
# 在仓库根目录或 education 目录启动全新的 Python 3.12 内核，按顺序运行。[中文讲义](../research/LEARNING_GUIDE.md)给出推导和阅读路径。
#
# 这份练习只用标准库和仓内代码。直接调用部分真实工程函数，用手写小数据检验算法，再从已经评分的数字档案复算比较。它不加载私有档案，不启动模型，不重跑原始推理。

# %%
import json
import math
import sys
from datetime import date
from itertools import product
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

home = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
root = next(p for p in (home, home.parent) if (p / "research/R26_TIME.md").is_file())
app = root / "examples/emotional-companion"
sys.path[:0] = [str(app), str(root / "experiments")]
from core import credit, relative, cycles, credit_bounds, next_private, time_scope
from ranking import bm25, rrf

assert Path(credit.__file__).resolve().parent == app / "core"
def archive(name):
    return json.loads((root / "results" / name).read_bytes())

def close(actual, expected):
    assert math.isclose(actual, expected, abs_tol=1e-9), (actual, expected)

print("已识别陪伴模块和实验记录")

# ## 1　同一个日期，两个查找结果
#
# 先在草稿纸上写出“1 月 10 日提过的地址”和“1 月 10 日的地址”各指哪一条。下方把解析函数接到两行教学数据。实际写库和重试验证见 R26。

# %%
rows = [
    dict(source="甲", recorded_on="2026-01-10", event_on="2026-01-02", value="松庭"),
    dict(source="乙", recorded_on="2026-01-11", event_on="2026-01-10", value="雨巷"),
]
today = date(2026, 1, 12)

def targets(question):
    axis = time_scope.axis(question)
    first, last = time_scope.bounds(question, today)
    assert first and first != "invalid" and not last, "本小练习要求一个明确时间点"
    return [r["source"] for r in rows if r[axis].startswith(first)]

for text, expected in [("1月10日提过的地址", ["甲"]), ("1月10日的地址", ["乙"])]:
    assert targets(text) == expected
    print(text, time_scope.axis(text), targets(text))
assert time_scope.bounds("1月10日至11日", today) == ("2026-01-10", "2026-01-11")
assert time_scope.time_window("2025年2月29日", today) == "invalid"
assert time_scope.planned("fact", "2026-01-13", today.isoformat())

# ## 2　旧页面不能取消新页面的隐私要求
#
# 临时 SQLite 只保存随机代号。先模拟甲页面发起请求，再模拟乙页面重新提出要求，最后让旧页面迟到。接着核对旧档案已删除当前值的真实回归记录。

# %%
with TemporaryDirectory() as tmp:
    db = Path(tmp) / "toy.sqlite"
    first = next_private.arm(db, "synthetic")
    assert next_private.current(db, "another") is None
    second = next_private.arm(db, "synthetic")
    assert not next_private.finish(db, "synthetic", first)
    assert next_private.current(db, "synthetic") == second
    assert next_private.finish(db, "synthetic", second)
    assert not next_private.finish(db, "synthetic", second)
print("旧代号无权消费新请求，同一请求最多消费一次")

original = json.loads((root / "experiments/live_challenge2/baseline.json").read_bytes())
fixed = archive("r26/repaired.json")
a, b = original["checks"], fixed["checks"]
assert set(a) == set(b) and original["probe_sha256_lf"] == fixed["probe_sha256_lf"]
assert all(v["expected"] == b[k]["expected"] for k, v in a.items())
assert b["legacy_removed.no_revive"]["observed"]["projected"] == []
print("合成历史", len(fixed["worlds"]), "检查项", len(b),
      "已修", sum(not a[k]["ok"] and b[k]["ok"] for k in a),
      "退步", sum(a[k]["ok"] and not b[k]["ok"] for k in a))

# ## 3　找到一条与找齐全部
#
# 候选仅用虚构语句。输入的稠密分数为手设，日期词法分数与倒数秩融合使用项目实现。先猜三条候选谁会入选，再观察最终的全证据指标。

# %%
texts = ["第一次排练很紧张", "老师陪我走了一遍", "周末去湖边", "湖风很舒服", "后来上台放松了", "我也去跑步"]
day = [0, 0, 1, 1, 2, 2]
dense = [.80, .45, .77, .78, .769, .70]
docs = [" ".join(x for d, x in zip(day, texts) if d == t) for t in range(3)]
peak = [max(s for d, s in zip(day, dense) if d == t) for t in range(3)]

def standard(values):
    mu = fmean(values)
    sd = math.sqrt(fmean((x-mu)**2 for x in values))
    return [(x-mu)/sd if sd > 1e-12 else 0. for x in values]

lex = standard(bm25("排练上台有什么变化", docs))
prior = [.4*a + .6*b for a, b in zip(lex, standard(peak))]
fused = rrf(dense, [prior[d] for d in day], offset=60)

def top(scores, k):
    return sorted(range(len(scores)), key=lambda i: (-scores[i], -i))[:k]

def coverage(selected, references):
    truth = set(references)
    hits = len(set(selected) & truth)
    return (hits / len(truth) if truth else 0., bool(hits), bool(truth and hits == len(truth)))

for name, scores in [("单句", dense), ("日期融合", fused)]:
    chosen = top(scores, 3)
    print(name, chosen, "召回率、任一、全部", coverage(chosen, [0, 4]))
assert coverage([0, 0], [0, 4]) == (.5, True, False)
assert coverage([], []) == (0., False, False)

# %%
retrieval = archive("r09/holdout/holdout-audit.json")["methods"]
def retrieval_row(key):
    result = retrieval[key]["all_positive"]
    assert result["n"] == 566
    return result["recall_at_5"], result["any_hit"]["count"], result["all_hit"]["count"]

plain, hybrid = map(retrieval_row, ("bge", "hybrid"))
print("ES-MemEval 已评分，K=5，严格逐题召回、任一题数、全部题数")
for k, (rec, any_n, all_n) in zip(("BGE", "R09H"), (plain, hybrid)):
    print(k, f"{rec:.2%}", any_n, all_n)
print("差值", f"{100*(hybrid[0]-plain[0]):+.2f} 个百分点", hybrid[1]-plain[1], hybrid[2]-plain[2])
assert (hybrid[1]-plain[1], hybrid[2]-plain[2]) == (-1, 19)

# ## 4　G 允许两条反应都来自同一个动作吗
#
# 只有一个动作，两个相同的正反馈。每条反馈有 1/4 权重与动作无关，余下 3/4 指向该动作。先列出四种指向，再把重复占用来源的路径删掉。场景与参数均为教学设定。

# %%
def edge(index, agrees):
    hit = (.5, 1.5) if agrees else (1.5, .5)
    return credit.Cue(.25, (credit.Link(index, .75, hit, hit[::-1]),))

def binary(exclusive=True):
    return credit.Model(contexts=1, options=2, hazards=(0.,), shared=1., exclusive=exclusive)

duplicate = credit.Block((0,), (edge(0, True), edge(0, True)))
for distinct in (False, True):
    weights = binary(distinct).compile(duplicate).value
    manual = []
    for factor in (.5, 1.5):
        paths = [(.25 if not i else .75*factor)*(.25 if not j else .75*factor)
                 for i, j in product((0, 1), repeat=2) if not (distinct and i == j == 1)]
        manual.append(sum(paths))
    assert tuple(manual) == weights
    print("限制重复占用", distinct, "非归一化质量", weights, "动作1后验", round(weights[1]/sum(weights), 4))
assert binary().compile(duplicate).value == (.25, .625)

# ## 5　H 和 J 去掉什么，也损失什么
#
# 令一行代表一次完成的会话。两次行动依次为 1、0，反馈依次为正、负。两条都支持动作 1。第二行反过来行动并交换反馈符号。J 同时保持每行、每列的正反馈数。再把两行替换为同样的符号，看看有几种合法排列。

# %%
model = binary()
two = credit.Block((0, 0), (edge(0, True), edge(1, True)))
unanimous = relative.condition(model, two, (True, True))
assert unanimous.given_count == (1., 1.)
left = cycles.Row(two, (True, False))
right = cycles.Row(two, (False, True))
conditional = relative.condition(model, two, left.signs).given_count
pair = cycles.channels(model, left, right)
u, v = .25 + .75*.5, .25 + .75*1.5
close(conditional[1], v**2/(u**2 + v**2))
close(pair.within[1], v**4/(u**4 + v**4))
assert pair.support == 2
fixed_order = cycles.channels(model, left, left)
assert fixed_order.support == 1 and fixed_order.within == (1., 1.)
print("H 的条件质量", tuple(round(x, 4) for x in conditional))
print("J 的排列数", pair.support, "条件质量", tuple(round(x, 4) for x in pair.within))
print("只有一种排列时", fixed_order.within)

# ## 6　用原始计数检查 G、H、J 的消融
#
# 第 16 轮比较普通来源独立与联合归因，第 19 轮另配平来源边际。观察两项差值是否同向。下表按预测机会合并，零偏好场景另报越界人数。

# %%
def match_rate(totals, key):
    c = totals[key]["counts"]
    value = c["correct"] / c["cases"]
    assert abs(value - totals[key]["match"]) < 1e-6
    return 100*value

print("面板             G         H         J     G−独立    G−配平  单位为百分点")
for panel in ("test", "ood", "bias-ood", "order-ood"):
    stats = archive(f"ghj/{panel}.json")["results"]
    fair19 = stats["19"]["totals"]
    g, h, j = (match_rate(fair19, x) for x in ("G", "H", "J"))
    assert "16" not in stats or math.isclose(g, match_rate(stats["16"]["totals"], "joint"))
    print(f"{panel:12s} {g:8.2f} {h:9.2f} {j:9.2f} "
          f"{g-match_rate(fair19,'G_ind'):9.3f} {g-match_rate(fair19,'G_matched'):9.3f}")
null = archive("ghj/null-direction.json")["coverage"]
for group in ("all", "N3"):
    r = null[group]
    print(group, "越线人数 H、J、总人数", r["h_crossed"], r["j_crossed"], r["people"])
claims = archive("ghj/decisions.json")["primary"]["decisions"]
print("通过的预定主张", [key for key, value in claims.items() if value["passed"]])

# ## 7　K 的最坏情况递推
#
# 三天的观测表为手造。每条含名义值、最小值和最大值。穷举每一天用名义值或改取任一端点的情况，验证真实代码返回的上下界。只有当天测量表不因改写之前的故事而变化，这个对照才成立。

# %%
data = [(.5, 0., .75), (.4, -.6, .4), (.2, -.7, .6)]
tracker = credit_bounds.CreditBounds(budget=2)
for d in data:
    tracker.update(credit_bounds.Observation(*d))

def brute(table, budget, h=1/24, gain=.8):
    scores = []
    for path in product((0, 1, 2), repeat=len(table)):
        if sum(i != 0 for i in path) > budget:
            continue
        s = 0.
        for day, i in zip(table, path):
            s = math.atanh((1-2*h)*math.tanh(s)) + math.atanh(gain*day[i])
        scores.append(math.tanh(s))
    return min(scores), max(scores)

for budget in (0, 1, 2):
    bounds = tracker.bounds(budget)
    for x, expected in zip(bounds, brute(data, budget)):
        close(x, expected)
    print("可质疑天数", budget, "方向分数范围", tuple(round(x, 4) for x in bounds))
assert tracker.bounds(0)[0] > tracker.bounds(1)[0] > 0 > tracker.bounds(2)[0]

# %%
# 只取已公开、已完成评分的模拟人物计数，不用生成器和原始历史。
people = archive("stability/test-people.json")
means = archive("stability/test-means.json")
def read_actor_rates(key):
    names = people["fields"][key]
    column = sorted(people["fields"]).index(key)
    actor_counts = [dict(zip(names, row["counts"][column], strict=True))
                    for row in people["people"]]
    return [(row["hits"]/row["n"], row["harm"]/row["n"]) for row in actor_counts]

for arm in ("k0", "k1", "k_raw0", "r21x_ridge"):
    rates = read_actor_rates(arm)
    accuracy, harm = map(fmean, zip(*rates))
    close(accuracy, means[arm]["accuracy"]["mean"])
    close(harm, means[arm]["harm"]["mean"])
    print(arm, len(rates), f"命中率 {accuracy:.2%}  错误切换率 {harm:.2%}")
tests = archive("stability/test-null-tests.json")["decisions"]
print("主指标通过，附加约束未通过", [t["id"] for t in tests if t["primary_pass"] and not t["pass"]])
print("通过全部条件", [t["id"] for t in tests if t["pass"]])

# ## 8　LangMem 对照和选项顺序
#
# 先用手写标签。所有选择已从展示序号映射回行为身份。无效回答记错。第二段只用已评分的开发人物汇总，检查每个指标的交集界限，不访问其他人物。

# %%
gold = (0, 1, 2, 1)
forward = (0, 1, 2, -1)
reverse = (0, 0, 2, 1)
def hits(pred):
    return {i for i, (x, y) in enumerate(zip(pred, gold, strict=True)) if x == y}
a, b = hits(forward), hits(reverse)
print("正序、反序、同时正确", sorted(a), sorted(b), sorted(a & b))
assert len(a & b) == 2 < min(len(a), len(b))

dev = archive("r14p/r14p-user_a-q4-v3-paired.json")["algorithms"]
def audit_pair(row, endpoint):
    trials = row["outcomes"]
    (left, nl), (right, nr) = [trials[order]["metrics"]["counts"][endpoint]
                               for order in ("forward", "reverse")]
    both, n = row["both_orders"][endpoint]
    assert nl == nr == n and max(0, left+right-n) <= both <= min(left, right) <= n
    return left, right, both, n

for row in dev.values():
    for endpoint in ("psa", "pre", "cs", "pet"):
        audit_pair(row, endpoint)
print("V3 单人开发回放，末测命中，依次为正、反、交集、分母")
for arm in ("none", "last", "k_advice", "prompt_memory7", "gradient7", "metaprompt_two7"):
    print(arm, audit_pair(dev[arm], "psa"))
assert audit_pair(dev["gradient7"], "psa") == (18, 15, 14, 28)
print("离线练习全部完成")

# ## 离开 Notebook 前
#
# 1. 将反馈来源的外部权重从 0.25 调至 0.5，同时调整边权使其和仍为 1。先重推手算，再更新断言。为什么这只改变模拟假设？
# 2. 将第二天的下限从 −0.6 调低，寻找允许质疑一天时下界首次为负的位置。试着证明第 7 节的两端随预算单调外扩。
# 3. 解释为什么同一位开发人物的两个菜单顺序无法当成两位独立人物。用纸笔给出正序 18 题、反序 15 题、分母 28 时所有可能的交集数。
# 4. 把第 3 节候选预算降到一条。你能令两条必需证据同时被取回吗？写清本题检索上限。
