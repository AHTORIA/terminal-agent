"""Reproduce the compact R24 outcome table from the signed-off, data-free aggregate."""
from pathlib import Path
import hashlib
import json
import math


HERE = Path(__file__).resolve().parents[1]
SHA = '9922f65881a06235a810a3ea259cb38a32ae9d84edd31e77411930487395edd7'


def report(doc):
    r = doc['result']
    methods = r['test']['arms']
    scores = r['primary']
    actual = [k for k in methods if '/' not in k]
    if len(actual) != 19 or len(doc['receipts']) != 126:
        raise ValueError("Incomplete panel")
    totals = [a for c in ('test', 'null') for a in r[c]['costs']]
    if len(totals) != 126 or sum(c['decisions'] for c in totals) != 3919104:
        raise ValueError("Incomplete jobs")
    print("| 策略 | 自由日损失 | 清晰 | 其他 | 每人试探 | 实际行动期望效用 |")
    print("|---|---:|---:|---:|---:|---:|")
    for k in sorted(actual, key=lambda a: methods[a]['mean']['loss']):
        arm = methods[k]
        g, m = arm['groups'], arm['mean']
        print(f"| {k} | {m['loss']:.6f} | {g['clean']['loss']:.6f} | {g['other']['loss']:.6f} |"
              f" {m['trials']:.3f} | {m['action_u']:.6f} |")
    print()
    print("| 登记比较 | 改善 | 配对区间 | 改善人数 | 退步人数 | Holm p | 结果 |")
    print("|---|---:|---|---:|---:|---:|---|")
    for k, score in scores.items():
        if k == 'P6':
            continue
        a, b = score['first'], score['second']
        delta = methods[b]['mean']['loss'] - methods[a]['mean']['loss']
        lo, hi = score['interval']
        if not math.isclose(delta, score['mean'], abs_tol=1e-11):
            raise ValueError(k)
        passed = delta >= .002 and lo > 0 and score['holm'] < .05
        if passed != score['passed']:
            raise ValueError(k)
        print(f"| {k} {a} 对 {b} | {delta:.6f} | [{lo:.6f}, {hi:.6f}] | {score['better']} |"
              f" {score['worse']} | {score['holm']:.5f} | {'通过' if passed else '未通过'} |")
    s = scores['P6']
    n = r['null']['n']
    p = r['null']['arms'][s['method']]['mean']['ever']
    q = methods[s['method']]['mean']['ever']
    bound = math.exp(-n * (p*math.log(p/.05)+(1-p)*math.log((1-p)/.95)))
    if not (q == s['test_ever'] and p == s['null_ever'] and math.isclose(bound,s['p'])):
        raise ValueError('P6')
    print(f"\nP6 的无方向组曾断言率为 {p:.6%}，有方向组为 {q:.6%}。"
          f"上界为 {bound:.8f}，Holm 校正后为 {s['holm']:.8f}。")


if __name__ == '__main__':
    raw = (HERE / 'results/r24/summary.json').read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Unrecognized release")
    report(json.loads(raw))
