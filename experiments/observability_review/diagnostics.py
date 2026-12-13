"""Descriptive post-hoc mechanisms. No alternate outcomes or scoring rules."""
from fractions import Fraction as F
from hashlib import sha256

from reconstruct import DOMAIN, Q, key4, draw


def edge_support(rows):
    # Exact compatible means in the mirror construction without verification.
    c=F(160,1024)
    lo=max(c/F(7,8),1-c/F(1,8))
    hi=1-lo
    delta=hi-lo
    checks={}
    for s in ("b7","b8"):
        # Collapse the identical observations before counting.
        by_cluster={r["cluster"]:r for r in rows if r["scene"]==s and not r["budget"]}
        part={}
        for m in ("capacity","vexact","linkbayes"):
            ranges=[(v["predictions"][m]["lo"],v["predictions"][m]["hi"]) for v in by_cluster.values()]
            part[m]=dict(observations=len(ranges),min_left=min(l for l,h in ranges),
                         max_right=max(h for l,h in ranges),
                         include_negative=sum(l<=-delta<=h for l,h in ranges),
                         include_positive=sum(l<=delta<=h for l,h in ranges))
        checks[s]=part
    return dict(mean_low=str(lo),mean_high=str(hi),half_range=str(delta),
                lower_bound_expected_length=str(F(9,10)*2*delta),checks=checks)


def structural(rows,metrics):
    out={}
    for q in Q:
        sub=[r for r in rows if r["valid"] and r["budget"]==q]
        candidate=[r["predictions"]["capacity"] for r in sub]
        record={}
        for other in ("relaxed","no_sign"):
            compared=[r["predictions"][other] for r in sub]
            narrower=wider=miss_cost=0
            for row,p,z in zip(sub,candidate,compared):
                truth=row["delta"]
                narrower+=int(p["lo"]>z["lo"] or p["hi"]<z["hi"])
                wider+=int(p["lo"]<z["lo"] or p["hi"]>z["hi"])
                miss_cost+=int(max(p["lo"]-truth,truth-p["hi"],0)>max(z["lo"]-truth,truth-z["hi"],0))
            group=metrics["valid"][str(q)]
            record[other]=dict(n=len(sub),inward=narrower,outward=wider,more_miss_cost=miss_cost,
                               gain=group[other]["interval_score"]-group["capacity"]["interval_score"])
        if q:
            exposed=[r["scene"] for p,r in zip(candidate,sub)
                     if p["lo"]>p["meta"]["verified"][0] or p["hi"]<p["meta"]["verified"][1]]
            record["active_report_bound"]=dict(n=len(sub),tightened=len(exposed),b0=exposed.count("b0"))
        out[str(q)]=record
    return out


def selection(rows):
    # The b11 report channel favors successes on one arm and failures on the other.
    pref={}
    for i in range(20):
        k=sha256(DOMAIN+b"b11"+key4(i)).digest()
        fav=int(draw(k,257)[5]<512)
        pref[sha256(b"r31/cluster/"+k).hexdigest()[:24]]=2*fav-1
    stats={}
    for q in Q:
        sub=[r for r in rows if r["scene"]=="b11" and r["budget"]==q]
        stats[str(q)]=dict(clusters=len(sub),reports=sum(r["n_reports"] for r in sub),
                           true_aligned=sum(r["delta"]*pref[r["cluster"]]>0 for r in sub),
                           point_aligned=sum(r["predictions"]["linkbayes"]["estimate"]*pref[r["cluster"]]>0
                                             for r in sub))
    return stats


def probe(rows,metrics):
    def gap(i,q,m):
        g=metrics[f"b{i}"][q]
        return g[m]["interval_score"]-g["capacity"]["interval_score"]
    b=[gap(i,"0.125","vexact") for i in range(10)]
    f=[gap(i,"pooled","linkbayes") for i in range(10)]
    positive=[gap(i,str(q),"linkbayes")>0 for i in range(10) for q in Q]
    return dict(mirror_support=edge_support(rows),clipping=structural(rows,metrics),b11_selection=selection(rows),
                B_full_by_scene=b,B_excluding_b0=sum(b[1:])/9,B_share_b0=b[0]/sum(b),
                F_by_scene=f,F_positive_cells=sum(positive),F_total_cells=len(positive))
