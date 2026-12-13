"""Render aggregate checks without loading an archive, model or raw checkpoint."""
from pathlib import Path
import json
import argparse

HERE=Path(__file__).resolve().parent
RESULTS=HERE.parents[1]/"results/r14p"


def table(path):
    report=json.loads(path.read_bytes())
    meta=report["run"]
    rows=report["algorithms"]
    text=["# "+path.stem+"　逐方法复核表","",
          f'公开合成轨迹，固定前缀重放。模型摘要 {meta["model"][:12]}，提取 {meta.get("observer","classic")}，'
          f'读出 {meta.get("reader","legacy")}，编辑预算 {meta["cap"]}，单次编辑 {meta["output"]}，'
          f'读出上限 {meta.get("read_limit",48)}。会话数 {meta["sessions"]}。',
          f'完整数据见 [{path.name}]({path.name})。',""]
    text.extend(["命中依次为末测、跨情境成对、变化前后成对、变化前。原序和反序是同一批问题。"
                 "变动为选择不同的题数，含无效与有效间的变化。失败窗口未替换旧策略。"
                 "合计为逻辑成本，共用提取和完全相同读出按每个使用方法计费一次。"
                 "用量缺失的尝试留在请求分母，token 只累加收到的计量。两种顺序都计。", "",
                 "| 方法 | 原序命中 | 反序命中 | 变动 | 无效原/反 | 编辑窗/失败/变化 | 请求/已计量 | 输入/输出 token | HTTP 秒 |",
                 "|---|---|---|---:|---|---|---|---|---:|"])
    def entry(row):
        m=row["metrics"]
        return " · ".join(f"{m['counts'][key][0]}/{m['counts'][key][1]}" for key in ("psa","cs","pet","pre"))
    for name,r in sorted(rows.items()):
        x,y=[r["outcomes"][order] for order in ("forward","reverse")]
        if (len(x["choices"])!=len(y["choices"]) or
                sum(a!=b for a,b in zip(x["choices"],y["choices"]))!=r["order_sensitive"]):
            raise ValueError("Inconsistent comparison")
        for q in (x,y):
            if q["choices"].count(-1)!=q["metrics"]["invalid"]:
                raise ValueError("Dropped invalid")
        costs=(r["extraction"],r["editor"],x["reader"],y["reader"])
        sums={k:sum(v[k] for v in costs) for k in ("attempts","complete_usage","prompt","output","seconds")}
        text.append(f'| {name} | {entry(x)} | {entry(y)} | {r["order_sensitive"]} | '
                    f'{x["metrics"]["invalid"]}/{y["metrics"]["invalid"]} | '
                    f'{r["editor_windows"]}/{sum(r["editor_errors"].values())}/{r["changes"]} | '
                    f'{sums["attempts"]}/{sums["complete_usage"]} | {sums["prompt"]}/{sums["output"]} | '
                    f'{sums["seconds"]:.2f} |')
    actual=report["distinct_http_for_selected"]
    text.extend(["",f'本表 {len(rows)} 个方法共 {actual["attempts"]} 次不同 HTTP 尝试，'
                 f'{actual["complete_usage"]} 次完整用量，输入 {actual["prompt"]}、输出 {actual["output"]} token，'
                 f'合计等待 {actual["seconds"]:.3f} 秒。未包含启动时间。'
                 "不同阶段的表之间可能共用同一次请求，不要跨表累加。"])
    return ("\n".join(text)+"\n").encode()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("filename",type=Path,nargs="+")
    parser.add_argument("--create",action="store_true")
    args=parser.parse_args()
    for path in args.filename:
        src=(RESULTS/path).resolve()
        if src.parent!=RESULTS or src.suffix!=".json":
            raise ValueError("Expected a replay receipt under results/r14p")
        dest=src.with_suffix(".md")
        expected=table(src)
        if args.create and not dest.exists():
            with dest.open("xb") as f:
                f.write(expected)
        if dest.read_bytes().replace(b"\r\n",b"\n")!=expected:
            raise ValueError("Aggregate report differs")
        print(dest.name,"verified")


if __name__=="__main__":
    main()
