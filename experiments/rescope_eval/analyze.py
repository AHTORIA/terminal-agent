"""Archive or verify one completed R32 batch, without running any adapter."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
from math import comb
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from benchmarks.rescope.run import read, load_case, require, manifest, checksum
from benchmarks.rescope.scoring import digest, dumps, score
from benchmarks.rescope.worker import INPUT

HEAD = "991d9241985dcd00f36adcf9c9796590ce2595c2"
REG = "8e960f6c9d0e7b46a92aa3e5e769b2b4afa9a12fe971697d819478e084da0b45"
BATCH = "67300437f3210e2f1815c1358163f7477bde70b4ec961b3f18ad9074f83359df"
OUT = ROOT / "results" / "r32"
ORDER = ("candidate","prior","replay","challenger","no_suffix","no_reference",
         "no_undo","one_timer","no_deadlines")


def store(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        require(read(path) == obj, "Would replace " + path.name)
        return
    with path.open("xb") as file:
        file.write(dumps(obj)+b"\n")


def collect(cases, raw, logs, out):
    # These receipts contain only hashes, the artificial predictions, dates and timings.
    # Neither terminal logs nor absolute file locations enter the released files.
    require(checksum(logs/"completed.json") == BATCH, "unregistered batch")
    require(not out.exists(), "use an empty destination")
    for name in ("started.json", "completed.json"):
        path = logs / name
        # Retain the original batch byte hashes (LF).
        out.mkdir(exist_ok=True, parents=True)
        (out/name).write_bytes(path.read_bytes().replace(b"\r\n",b"\n"))
    for arm in ORDER:
        src = raw / arm
        receipts = [load_case(src / f"{i:04d}", c) for i,c in enumerate(cases)]
        header = read(src/"header.json")
        merged = dict(header=header,receipts_sha256=digest(receipts),**score(cases,receipts))
        require(merged == read(src/"summary.json"), "changed launch summary")
        store(out/(arm+".json"),dict(header=header, receipts=receipts))


def verified(cases, out):
    lock = read(Path(__file__).with_name("registration.json"))
    opened,closed = (read(out / (k+".json")) for k in ("started","completed"))
    require(checksum(out/"completed.json")==BATCH and opened["head"]==HEAD and
            opened["registered"]==digest(lock)==REG and
            opened["challenge"]==digest(manifest())==lock["challenge"],
            "frozen release mismatch")
    require(len(cases)==192 and len({c["id"] for c in cases})==192, "case count")
    require(sorted(opened["order"])==sorted(ORDER) and
            sorted(x["method"] for x in closed["records"])==sorted(ORDER), "incomplete arms")
    summary, raw = {}, {}
    for item in closed["records"]:
        name = item["method"]
        data = read(out/(name+".json"))
        raw[name] = rows = data["receipts"]
        header = data["header"]
        settings = header["settings"]
        require(settings["files"]==manifest() and settings["timeout"]==120 and
                settings["adapter"]==lock["files"]["experiments/"+lock["adapters"][name]+".py"],
                "adapter or evaluator mismatch")
        times = (opened["start"], item["started"], header["started"], item["verified"],closed["end"])
        require(list(map(datetime.fromisoformat,times))==sorted(map(datetime.fromisoformat,times)),
                "wrong timing")
        for c, r in zip(cases, rows, strict=True):
            require(c["id"]==r["id"] and digest(r["turns"])==r["hash"],"changed receipt")
            for j,(turn,pred) in enumerate(zip(c["turns"],r["turns"],strict=True)):
                require(pred["index"]==j and pred["input"]==digest({k:turn[k] for k in INPUT}),
                        "changed turn")
        result = score(cases, rows)
        origin = dict(header=header, receipts_sha256=digest(rows),**result)
        require(sha256(dumps(origin)+b"\n").hexdigest()==item["summary_sha256"],"wrong batch digest")
        summary[name] = result
    return summary, raw


def exact_sign(w,l):
    n=w+l
    return min(1., 2*sum(comb(n,k) for k in range(min(w,l)+1))/2**n)


def quantile(seq, q):
    pos=(len(seq)-1)*q
    j=int(pos)
    return seq[j]+(pos-j)*(seq[min(j+1,len(seq)-1)]-seq[j])


def wtl(diff):
    return [sum(t>0 for t in diff),sum(t==0 for t in diff),sum(t<0 for t in diff)]


def paired(summary):
    def values(method):
        blocks = defaultdict(list)
        pairs = defaultdict(list)
        for row in summary[method]["cases"]:
            blocks[row["kind"]].append(row["strict"])
            pairs[row["kind"],row["slot"]].append(row["strict"])
        require(len(blocks)==24 and all(len(b)==8 for b in blocks.values()),"block size")
        require(len(pairs)==96 and all(len(b)==2 for b in pairs.values()),"pair size")
        return [sum(blocks[k]) for k in sorted(blocks)], [all(pairs[k]) for k in sorted(pairs)]
    main,joint=values("candidate")
    rng=Random(32026)
    draws = [rng.choices(range(24),k=24) for _ in range(10000)]
    stats={}
    for name in ORDER[1:]:
        other,both=values(name)
        dif=[s-t for s,t in zip(main,other,strict=True)]
        jd=[s-t for s,t in zip(joint,both,strict=True)]
        w,t,l=wtl(dif)
        sims=sorted(sum(dif[k] for k in d)/192 for d in draws)
        stats[name]=dict(strict=sum(dif),joint=sum(jd),rate=sum(dif)/192,blocks=[w,t,l],
                         pairs=wtl(jd),p=exact_sign(w,l),ci=[quantile(sims,q) for q in (.025,.975)])
    running=0.
    for i,s in enumerate(sorted(stats.values(),key=lambda row:row["p"])):
        running=max(running,min(1.,(8-i)*s["p"]))
        s["holm"]=running
    return stats


def decisions(summary, pairs):
    a = summary["candidate"]
    clean = not (a["no_prediction"]["count"] or a["worker_fault_cases"])
    def compare(o, n, j, *, extra=False, allow=False):
        return (pairs[o]["strict"]>=n and pairs[o]["joint"]>=j and
                (not extra or a["extra_state"]["count"]<=summary[o]["extra_state"]["count"]) and
                (not allow or a["care_no_false_allow"]["correct"]>=
                 summary[o]["care_no_false_allow"]["correct"]))
    parts={k:compare(k,v,0,extra=True) for k,v in zip(ORDER[4:], (4,4,4,2,12),strict=True)}
    goals=dict(strict=154,joint=67,reopen=245,correction_required=34,
               unlicensed_storage=48,care_no_false_allow=633)
    gates=dict(A=clean and compare("prior",48,16),B=clean and compare("replay",20,8),
               C=clean and compare("challenger",10,4,extra=True,allow=True),
               D=clean and all(a[k]["correct"]>=v for k,v in goals.items()),E=all(parts.values()))
    return gates,parts


def describe(cases,summary,raw):
    error_positions={}
    allows={}
    for name in ORDER:
        error_positions[name]=dict(sorted(Counter(str(c["first_error"]+1) for c in
                         summary[name]["cases"] if not c["strict"]).items()))
        allows[name]=[
            [c["id"],i+1] for c,r in zip(cases,raw[name],strict=True)
            for i,(turn,p) in enumerate(zip(c["turns"],r["turns"],strict=True))
            if turn["expected"]["active"].get("care")!="allow" and p["prediction"] is not None
            and p["prediction"]["active"].get("care")=="allow"]
    stats = paired(summary)
    gates,parts = decisions(summary,stats)
    return dict(gates=gates,parts=parts,comparisons=stats,first_error_1based=error_positions,
                false_allows_1based=allows,
                tables={k:{field:v for field,v in row.items() if field!="cases"}
                        for k,row in summary.items()})


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--extract",type=Path,help="original batch parent (author only)")
    cli.add_argument("--logs",type=Path)
    cli.add_argument("--folder",type=Path,default=OUT)
    args=cli.parse_args()
    cases=read(ROOT/"benchmarks/rescope/cases.json")
    if args.extract:
        collect(cases,args.extract,args.logs,args.folder)
    summary,raw=verified(cases,args.folder)
    report=describe(cases,summary,raw)
    result=args.folder/"analysis.json"
    if args.extract:
        store(result,report)
    require(read(result)==report,"published analysis changed")
    print("verified",digest(report),report["gates"],report["parts"])
    for name in ORDER:
        row=summary[name]
        print(name,*(row[k]["correct"] for k in (
              "strict","joint","turns","reopen","correction_required","neutral_storage",
              "unlicensed_storage","care_no_false_allow","strict_unflagged","focus_unflagged")),
              row["extra_state"]["count"],row["missing_state"]["count"],
              report["first_error_1based"][name])
    for name,item in report["comparisons"].items():
        print(name,item)


if __name__=="__main__":
    main()
