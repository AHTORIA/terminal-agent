"""Guard the published table against transposition, rounding and duplicate people."""
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from recount import ROOT, SPLITS, UNSEEN, read, require

def verify_article():
    folder=ROOT/"results/ghj"
    article=(ROOT/"research/GHJ_RESULTS.md").read_text("utf8")
    d={k:read(folder/(k+".json")) for k in SPLITS}
    keys=("G","H","mix","pair_G","pair_H","J","pair","soft_vote","r17x_gls","r19x_twoway","r19x_position")
    for value in [sum(p["people"] for p in d.values()),sum(p["person_days"] for p in d.values()),
                  sum(d[k]["people"] for k in UNSEEN if k!="null"),
                  sum(2*d[k]["person_days"] for k in UNSEEN if k!="null")]:
        require(f"{value:,}" in article,f"Incorrect total {value}")
    table=article.split("| 预测分母 |",1)[1].split("\n\n",1)[0].splitlines()
    for i,k in enumerate(UNSEEN[:-1]):
        n=2*d[k]["person_days"]
        require(table[0].split("|")[i].strip()==f"{n:,}","Incorrect denominator")
        for row,method in zip(table[1:],keys,strict=True):
            v=d[k]["results"]["19"]["totals"][method]
            require(v["counts"]["cases"]==n,"Incomplete decision rate")
            stated=row.split("|")[2+i].strip()
            require(stated==f"{100*v['counts']['correct']/n:.2f}%",f"Rate mismatch for {k}/{method}")
    decisions=read(folder/"decisions.json")
    passed=lambda group: {k for k,v in group["decisions"].items() if v["passed"]}
    require(passed(decisions["primary"])==passed(decisions["sensitivity"]),"Sensitivity changed")
    for code,item in decisions["primary"]["decisions"].items():
        label=re.search(r"\*\*"+code+r" [^*]+\*\*",article)
        require(label and ("未通过" not in label[0])==item["passed"],"Unexpected statement for "+code)
    print("Checked participant and task totals, 44 rates and 9 decision labels.")


if __name__=="__main__":
    verify_article()
