"""Development-only reproducibility. Never imported by the method or formal runner."""
from __future__ import annotations

from argparse import ArgumentParser
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter_ns

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import rival

PIN="0822d68fd03e218978ee1c64d75399500f45cd18d44219016ecae790281182bc"
DEV="c7f421478ffba0a60b18b3f665ff039cff20534da20c848e4cbbce70bf0231e2"
LOGITS="f2749ae7490130f72de5f19f16939782e0b7d43e64e1d9067ad067819687abb0"
REPORT=HERE/"diagnostics.json"


def require(predicate,msg):
    if not predicate:
        raise ValueError(msg)


def pinned():
    actual=sha256((HERE/"rival.py").read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    require(actual==PIN,"selector source changed")


def public():
    spec=importlib.util.spec_from_file_location("public_api",HERE.parents[1]/"benchmarks/episode_choices/api.py")
    api=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    dev=api.dev()
    q=json.loads((HERE/"public_logits.json").read_bytes())
    require(api.digest(dev)==DEV and api.digest(q)==LOGITS,"changed public inputs")
    samples=[]
    for item,features in zip(dev,q,strict=True):
        obs=item["obs"]
        require(len(features)==len(obs["history"]),"misaligned public features")
        samples.append((obs,features))
    return api,samples


def collect(api,samples):
    out=[]
    for obs,cross in samples:
        n=len(cross)
        key=api.digest(obs)
        before=api.encode([obs,cross])
        order=sorted(range(n),key=cross.__getitem__,reverse=True)
        choices={"empty":[],**{"top"+str(k):sorted(order[:k]) for k in (1,2,4)},
                 "positive":sorted(i for i in order[:4] if cross[i]>0),
                 "rival":rival.select(obs,None,cross,None),
                 "zero_logits":rival.select(obs,None,[0.]*n,None),
                 "half_logits":rival.select(obs,None,[x*.5 for x in cross],None)}
        require(before==api.encode([obs,cross]),"mutated input")
        out.append(dict(obs_sha256=key,predictions={m:api.normalize(p,n) for m,p in choices.items()}))
    return out


def report():
    pinned()
    api,samples=public()
    rows=collect(api,samples)
    require(collect(api,reversed(samples))==list(reversed(rows)),"order dependence")
    receipt=api.verify("dev",rows)
    require(not any(receipt["failures"].values()),"failed callback")
    g=api.grade("dev",rows)
    require(g["verified"]==receipt,"score receipt")
    summary={m:{track:{k:v for k,v in t.items() if k not in {"units","sums"}} for track,t in data.items()}
             for m,data in g["methods"].items()}
    return dict(selector=PIN,development=DEV,cross=LOGITS,verified=receipt,tracks=summary,rows=rows)


def benchmark():
    api,samples=public()
    for t in ("native","constructed"):
        # Time below is descriptive. Keep the two public tracks separate.
        subset=[pair for pair,item in zip(samples,api.dev(),strict=True) if item["gold"]["track"]==t]
        times=[]
        for _ in range(10):
            for obs,cross in subset:
                start=perf_counter_ns()
                rival.select(obs,None,cross,None)
                times.append((perf_counter_ns()-start)/1e6)
        print(t,"callbacks",len(times),"median_ms",round(statistics.median(times),3),
              "p95_ms",round(statistics.quantiles(times,n=20,method="inclusive")[-1],3))


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--record",action="store_true")
    p.add_argument("--time",action="store_true")
    args=p.parse_args()
    result=report()
    raw=(json.dumps(result,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n").encode("utf8")
    if args.record:
        with REPORT.open("xb") as f:
            f.write(raw)
    require(REPORT.read_bytes().replace(b"\r\n",b"\n")==raw,"changed diagnostic result")
    print("sha256",sha256(raw).hexdigest())
    print("strict exact forbidden boundary picked excess joint_strict")
    for method,tracks in result["tracks"].items():
        for group,t in tracks.items():
            metrics=t["average"]|t["joint"]
            print(group,method,*(round(metrics[k],4) for k in
                  ("strict","exact","forbidden","boundary","picked","excess","joint_strict")))
    if args.time:
        benchmark()


if __name__=="__main__":
    main()
