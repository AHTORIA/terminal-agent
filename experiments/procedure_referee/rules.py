"""Independent R14P-3 endpoint arithmetic. No imports from the replay/score stack."""
from __future__ import annotations

from itertools import product

PEOPLE = ("user_b", "user_c", "user_d")
MODELS = ("q4", "smp")
BUDGETS = ("cap", "native")
ORDERS = ("forward", "reverse")
PRIMARY = "k_advice"
EDITORS = ("prompt_memory1", "prompt_memory7", "gradient7", "metaprompt7",
           "metaprompt_one7", "metaprompt_two7")
NATIVE = ("prompt_memory7", "gradient7", "metaprompt7", "metaprompt_two7")
SIGNAL = ("signal_plain7", "signal_prompt_memory7", "signal_gradient7", "signal_metaprompt7")
BASIC = ("last", "log_last", "fewshot")
RAW = ("plain1", "plain7", *EDITORS)
CAP_ARMS = ("none", "facts", "fewshot", "last", "last_global", "vote", "batch", "point", "delete",
            "integral", "derivative", "cusum", "k_scope0", "k_advice", "k_scope0_fast", "k_advice_fast",
            "k_commit", "k_carry", "log_last", "log_majority", "log_bm25", "log_ctw", "log_pa",
            "log_pa_lag", "ix_memrl_value", "ix_ievo_matrix", "ix_request", *RAW)
NATIVE_ARMS = ("none", "last", PRIMARY, *NATIVE, *SIGNAL, "pid_prompt")
ARMS = {"cap": CAP_ARMS, "native": NATIVE_ARMS}
# Public action strings at the pinned MemPABench revision. Reverse changes presentation only.
MENU = {
    "tone_formality": ("Casual", "Consultative", "Formal"),
    "verbosity": ("Terse", "Detailed"),
    "emotional_engagement": ("Task-focused", "Relationship-focused"),
    "guidance_level": ("Assumed", "Guided"),
    "reasoning_visibility": ("Show", "Hide"),
    "uncertainty_expression": ("Express", "Hide"),
    "process_visibility": ("Silent", "Bookend", "Full narration"),
    "autonomy_level": ("Reactive", "Self-directed", "Autonomous"),
    "proactive_outreach": ("Low", "High"),
    "task_expansion": ("Low", "High"),
    "solution_breadth": ("Low", "High"),
    "capability_boundary": ("Suggest alternatives", "Find and hand off"),
    "information_elicitation": ("Infer", "Structured", "Iterative"),
    "topic_management": ("Organize", "One-at-a-time"),
}
DOMAINS = ("professional", "personal", "unclear")
ITEMS = tuple([f"pre_{i:02}" for i in range(1,6)] + [f"fin_{i:02}" for i in range(1,29)])


def check(ok, message):
    if not ok:
        raise ValueError(message)


def matrix(records, actor):
    """Return the answer key and relations derived from contexts, never from probe adjacency."""
    check(set(records) == set(ITEMS), "expected five early and 28 final labels")
    truth, names, final, early = [], [], {}, {}
    for i, item in enumerate(ITEMS):
        x = records[item]
        name, ctx = x["attribute"], x["context"]
        check(x["persona_id"] == actor and ctx in ("personal", "work") and name in MENU, "wrong item")
        check(tuple(x["allowed_settings"]) == MENU[name] and x["setting"] in MENU[name], "unknown setting")
        group = early if i < 5 else final
        check((ctx, name) not in group, "repeated cell")
        group[ctx,name] = i
        names.append(name)
        truth.append(MENU[name].index(x["setting"]))
    before = [(v,final[k]) for k,v in early.items()]
    check(all(truth[a] != truth[b] for a,b in before), "pre-change target did not change")
    contexts = [(final["work",m], final["personal",m]) for m in MENU]
    return dict(keys=truth, attributes=names, changes=before, contexts=[(a,b) for a,b in contexts
                if truth[a] != truth[b]], endpoints={b for _,b in before})


def canonical(attribute, choice):
    """Invalid, missing or normalized-by-guessing answers must not become hits."""
    if type(choice) is not str or choice not in MENU[attribute]:
        return -1
    return MENU[attribute].index(choice)


def endpoints(success, info):
    def paired(relations):
        return [sum(a in success and b in success for a,b in relations), len(relations)]

    def cell_rate(relations):
        return (sum(i in success for pair in relations for i in pair)/(2*len(relations))
                if relations else None)

    final = set(range(5,33))
    changed = info["endpoints"]
    counts = dict(psa=[len(success & final),28], pre=[len(success-final),5],
                  cs=paired(info["contexts"]), pet=paired(info["changes"]))
    aux = dict(e3_cellwise=cell_rate(info["contexts"]), e4_cellwise=cell_rate(info["changes"]))
    return dict(counts=counts, auxiliary=aux, changed=[len(success & changed),5],
                other=[len(success & (final-changed)),23])


def evaluate(info, predictions):
    """Intersect two hit sets. Valid agreement, disagreement and failures are disjoint diagnostics."""
    check(set(predictions) == set(ORDERS), "both menus required")
    hits, indices, metrics = {}, {}, {}
    for order, strings in predictions.items():
        check(len(strings) == 33, "missing read")
        ix = [canonical(a, v) for a,v in zip(info["attributes"],strings,strict=True)]
        indices[order] = ix
        hits[order] = {i for i,v in enumerate(ix) if v == info["keys"][i]}
        score = endpoints(hits[order], info)
        counts = score["counts"]
        score.update(invalid=ix.count(-1), psa=counts["psa"][0]/28,
                     cs=counts["cs"][0]/counts["cs"][1] if counts["cs"][1] else None,
                     pet=counts["pet"][0]/5)
        metrics[order] = score
    a,b = (indices[k] for k in ORDERS)
    x,y = (hits[k] for k in ORDERS)
    both = endpoints(x & y, info)
    unequal = sum(i != j for i,j in zip(a,b,strict=True))
    return dict(metrics=metrics, both=both, unequal=unequal,
                both_invalid=sum(i == j == -1 for i,j in zip(a,b,strict=True)),
                one_invalid=sum((i < 0) != (j < 0) for i,j in zip(a,b,strict=True)),
                valid_disagreements=sum(i >= 0 and j >= 0 and i != j for i,j in zip(a,b,strict=True)),
                agreement_wrong=sum(i == j >= 0 and i != t for i,j,t in zip(a,b,info["keys"],strict=True)),
                final_overlap=dict(both=len((x & y)-set(range(5))), forward_only=len((x-y)-set(range(5))),
                                   reverse_only=len((y-x)-set(range(5))), neither=len(set(range(5,33))-x-y))), indices


def contrast(scores, left, right, outcome):
    denominator = {"psa":28,"pet":5}[outcome]
    gaps = tuple(scores[left][a][outcome] - scores[right][a][outcome] for a in PEOPLE)
    total = sum(gaps)
    tail = sum(abs(sum(v)) >= abs(total) for v in product(*[(d,-d) for d in gaps]))
    draws = sorted(sum(gaps[x] for x in js)/(3*denominator) for js in product(range(3),repeat=3))
    return dict(differences=list(gaps), denominator_per_person=denominator, mean=total/(3*denominator),
                win_tie_loss=[sum(x>0 for x in gaps),gaps.count(0),sum(x<0 for x in gaps)],
                omit_person=[(total-x)/(2*denominator) for x in gaps],
                two_sided_sign=[tail,8], cluster_quantiles=[draws[0],draws[13],draws[-1]],
                cluster_win_tie_loss=[sum(x>0 for x in draws),draws.count(0),sum(x<0 for x in draws)])


def decision(scores):
    """Registered hypotheses on integer hits. Never select an order, model or winner per person."""
    checks = {}
    diagnostics = {}
    for model,budget in product(MODELS,BUDGETS):
        group = scores[model,budget]
        check(set(group) == set(ARMS[budget]), "missing or extra arms")
        for arm,rows in group.items():
            check(set(rows) == set(PEOPLE), "missing cluster")
            for row in rows.values():
                for k,n in (("psa",28),("pet",5)):
                    check(type(row[k]) is int and 0 <= row[k] <= n, "invalid endpoint")
        def total(name, key="psa", who=PEOPLE):
            return sum(group[name][person][key] for person in who)
        controls = EDITORS if budget == "cap" else NATIVE
        top = max(map(total,controls))
        best = [a for a in controls if total(a)==top]
        clean = [a for a in controls if all(r["windows"] and not r["errors"] for r in group[a].values())]
        def refit(people):
            return (total(PRIMARY,who=people)-max(total(arm,who=people) for arm in controls))/(28*len(people))
        distribution = sorted(refit(z) for z in product(PEOPLE,repeat=3))
        pair = [(PRIMARY, arm) for arm in group if arm!=PRIMARY]
        if budget=="cap":
            pair.append(("k_advice_fast","k_scope0_fast"))
            simple = {a:total(PRIMARY)>total(a) for a in BASIC}
            simple.update({"last_nonloss_"+a:group[PRIMARY][a]["psa"]>=group["last"][a]["psa"] for a in PEOPLE})
            official = {a:total(PRIMARY)>total(a) for a in controls}
            if model=="q4":
                checks.update(P1=simple,P2=official,
                              P3={"psa_gain":total(PRIMARY)>total("k_scope0"),
                                  "pet_nonloss":total(PRIMARY,"pet")>=total("k_scope0","pet")})
            else:
                checks["P5"] = simple | official
            checks.setdefault("P4",{}).update({
                model+"_pet_gain":total(PRIMARY,"pet")>total("k_commit","pet"),
                model+"_psa_nonloss":total(PRIMARY)>=total("k_commit")})
        else:
            signal = [("signal_"+arm,arm) for arm in ("gradient7","prompt_memory7")]
            pair.extend(signal)
            if model=="q4":
                checks["P6"] = {a:total(a)>total(b) for a,b in signal}
        diagnostics[model+"_"+budget] = dict(
            hits=group, strongest_official=best, strongest_hits=top,
            no_edit_error_all_people=clean, strongest_clean_hits=max(map(total,clean),default=None),
            reselected_drop=[refit([p for p in PEOPLE if p != a]) for a in PEOPLE],
            reselected_quantiles=[distribution[i] for i in (0,13,26)],
            comparisons={a+"-"+b:{k:contrast(group,a,b,k) for k in ("psa","pet")} for a,b in pair})
    return dict(by_person=list(PEOPLE), checks=checks, verdict={k:all(flags.values()) for k,flags in checks.items()},
                profiles=diagnostics)
