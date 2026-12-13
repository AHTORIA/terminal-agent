"""Render the eight pre-registered comparisons and all controlled outcomes from compact counters."""
from pathlib import Path
from argparse import ArgumentParser
import sys
import json

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from trial import ROOT,restore,validate
from panel import digest,summarize

SOURCE=ROOT/"results/stability"


def load(name):
    return json.loads((SOURCE/(name+".json")).read_bytes())


def fmt(x):
    return "—" if x is None else f"{100*x:.2f}"


def field(x):
    return f'{fmt(x["paired"])} [{fmt(x["low"])}, {fmt(x["high"])}]'


def render():
    decisions=load("test-null-tests")
    tables=[]
    for k,t in (("test","target"),("null","null")):
        rows=restore(load(k+"-people"))
        validate(rows,k)
        table=summarize(rows)
        if table!=load(k+"-means") or digest(rows)!=decisions["receipts"][t]:
            raise ValueError("Inconsistent receipt")
        tables.append(table)
    out=["# R21 完整模拟结果","",
         "固定合成日志，test 和 null 各 192 名模拟对象，各 30,720 个预测机会。"
         "以人为单位配对，先计算个人比例再求平均。主表中差为前项减后项，单位均为百分点。"
         "方括号为分场景抽人得到的 95% 百分位区间。p 为预登记的双侧翻号检验，八项一起 Holm 校正。",
         "","| 编号 | 前项 · 后项 | 指标 / 人 | 前项 | 后项 | 差与区间 | 调整 p | 含约束判定 |",
         "|---|---|---|---:|---:|---|---:|---|"]
    for d in decisions["decisions"]:
        z=d["estimate"]
        result="通过" if d["pass"] else "未通过"
        out.append(f'| {d["id"]} | {d["left"]} · {d["right"]} | {d["split"]} {d["metric"]} / {z["people"]} | '
                   f'{fmt(z["left"])} | {fmt(z["right"])} | {field(z)} | {d["p_holm"]:.6g} | {result} |')
    out+=["","## 附加约束","","| 编号 | 指标 / 人 | 要求整个区间落入 | 差与区间 | 判定 |",
          "|---|---|---|---|---|"]
    for d in decisions["decisions"]:
        for g in d["guards"]:
            z=g["estimate"]
            interval=f'[{fmt(g["minimum"])}, {fmt(g["maximum"])}]'
            out.append(f'| {d["id"]} | {g["split"]} {g["metric"]} / {z["people"]} | {interval} | {field(z)} | '
                       f'{"通过" if g["pass"] else "未通过"} |')
    out+=["","## 全部标识，按名称排列","",
          "以下为百分比。恢复统计 72 人，其他列为 192 人。错误切换、正确切换、断言与错断言均除以全部机会。"
          "空值表示方法没有对应输出。断言按绝对强度至少 0.5 计，匹配方法使用各自冻结的阈值。"
          "空偏好组另报曾断言、曾连续 7 天在同一情境同向断言、曾越过统计边界的人员比例。"
          "统计越界只列相同四方向边界的方法，和实际响应或断言不是一回事。"
          "变体间共享计算和部分决策。这里不开展 77 选 1 的检验。",
          "","| 方法 | 准确 | 首周恢复 | 保留 | 换向 | 错换 | 改对 | 断言 | 错断言 | null 断言 | null 曾断言 | null 持续 | null 越界 |",
          "|---|"+"---:|"*12]
    for name in sorted(tables[0]):
        cells=[]
        for split,metrics in enumerate(("accuracy recovery retain change harm benefit coverage wrong",
                                        "coverage ever persistent cross")):
            values=tables[split][name]
            for m in metrics.split():
                x=values.get(m)
                if x and x["people"]!=(72 if m=="recovery" else 192):
                    raise ValueError("Denominator")
                cells.append(fmt(x["mean"]) if x else "—")
        out.append("| "+name+" | "+" | ".join(cells)+" |")
    return "\n".join(out)+"\n"


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--create",action="store_true")
    args=cli.parse_args()
    target=SOURCE/"R21.md"
    report=render()
    if args.create:
        with target.open("x",encoding="utf8",newline="\n") as f:
            f.write(report)
    if target.read_text(encoding="utf8")!=report:
        raise ValueError("Bad report")
    print(target.name,digest(report))
