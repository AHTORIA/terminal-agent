"""Machine-readable decisions using only the registered multi-part criteria."""
from pathlib import Path
from math import log
from argparse import ArgumentParser
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from recount import read, require, ROOT, save, digest


def diagnostics(folder):
    power=folder/"r19-power"
    report=read(power/"summary.json")
    require((report["seed"],report["threshold"],report["people"],report["horizon"])==(1729,20,1000,60),"Power metadata")
    counts={}
    for k,ref in report["scenarios"].items():
        trace=read(power/(k+".json"))
        require(len(trace)==1000 and digest(trace)==ref["sha"],"Power trace mismatch")
        require(all((t is not None)==(peak>=log(20))
                    for h,j,_,a,b in trace for t,peak in ((h,a),(j,b))),"Threshold crossing mismatch")
        counts[k]=sum(j is not None for _,j,*_ in trace)
        require(counts[k]==ref["j"] and sum(h is not None for h,*_ in trace)==ref["h"],"Power counts")
    null=folder/"r17-null"
    h=read(null/"summary.json")
    rows=read(null/"traces.json")
    require(len(rows)==4000 and h["max_exact_error"]<1.e-12,"Null check size")
    for k,r in h["results"].items():
        selected=[t for g,i,t,*_ in rows if g==k]
        require(len(selected)==r["n"]==1000 and sum(t is not None for t in selected)==r["crossing"],
                "Null trial receipt")
    return counts


def decision(folder,alpha):
    ordinary=("test","ood")
    panels={k:read(folder/(k+".json"))["results"] for k in (*ordinary,"bias-ood","order-ood")}
    power=diagnostics(folder)
    out={}
    def comparison(n,s,k,m="match"):
        return panels[s][str(n)]["comparisons"][k][m]
    def advantage(n,s,k,minimum=.01,strict=False):
        v=comparison(n,s,k)
        effect=(v["delta"]>minimum if strict else v["delta"]>=minimum)
        return effect and v["swap"]<alpha
    def retained(n,s,k,strict=True):
        v=comparison(n,s,k)
        bound=min(v["stratified"]["ci"][0],v["raw_ci"][0])
        return bound>-.01 if strict else bound>=-.01
    def report(code,requirements):
        out[code]={"passed":all(requirements.values()),"requirements":requirements}
    first={f"{s}/{k}":advantage(16,s,k,strict=True)
           for s in ordinary for k in ("joint-independent","joint-latest")}
    for group in ("competition","delayed"):
        rates=panels["test"]["16"]["group_match"][group]
        first[group+"/direction"]=rates["joint"]>max(rates["independent"],rates["latest"])
    report("G1",first)
    second={}
    for s in ordinary:
        k="joint_delete-point34"
        v=comparison(16,s,k,"harm_per_day")
        second[s+"/harm"]=v["delta"]<0 and v["swap"]<alpha
        second[s+"/match"]=retained(16,s,k,strict=False)
        second[s+"/delay"]=comparison(16,s,k,"delay")["delta"]<=1.
    report("G2",second)
    report("G3",{f"{s}/{k}":advantage(16,s,k) for s in ordinary for k in ("joint-global","joint-separate")})
    report("H1",{k:advantage(17,"bias-ood",k) for k in ("H-G","H-centered")})
    report("H2",{"bias-ood/mix-G":advantage(17,"bias-ood","mix-G",.02),
                 **{s+"/preserve":retained(17,s,"mix-G") for s in ordinary}})
    report("H3",{k:advantage(17,"bias-ood",k) for k in ("mix-mix_independent","H-H_independent")})
    report("J1",{"mechanism_only/fixed":power["position_fixed"]==0,
                 "mechanism_only/power":power["strong"]>=500})
    report("J2",{**{k:advantage(19,"order-ood",k) for k in ("pair-mix","pair-r17x_gls","pair-r19x_twoway")},
                 **{s+"/preserve":retained(19,s,"pair-mix") for s in (*ordinary,"bias-ood")}})
    report("J3",{k:advantage(19,"order-ood",k) for k in ("pair-pair_matched","J-J_matched")})
    return dict(alpha=alpha,decisions=out)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--results",type=Path,default=ROOT/"results/ghj")
    args=cli.parse_args()
    record={k:decision(args.results,.05/n) for k,n in (("primary",3),("sensitivity",9))}
    for key,v in record.items():
        print(key,{k:x["passed"] for k,x in v["decisions"].items()})
    save(args.results/"decisions.json",record)
