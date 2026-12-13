"""Independent accounting from immutable per-request and per-arm JSON receipts."""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
import re

from rules import ARMS, DOMAINS, MENU, ORDERS, RAW, SIGNAL, check, evaluate

BASE = "Adapt the interaction style to what this user prefers. Follow the current request first."
HEX = re.compile("[0-9a-f]{64}")


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",",":"), ensure_ascii=False,
                             allow_nan=False).encode()).hexdigest()


def fingerprint(file):
    h = sha256()
    with file.open("rb") as f:
        for part in iter(lambda:f.read(1<<20), b""):
            h.update(part)
    return h.hexdigest()


def unique(pairs):
    result = dict(pairs)
    check(len(result)==len(pairs), "duplicate JSON member")
    return result


def read(file, expected=None):
    raw = file.read_bytes()
    if expected:
        check(sha256(raw).hexdigest()==expected, "digest mismatch")
    return json.loads(raw, object_pairs_hook=unique)


def direct(p):
    check(not p.is_symlink() and not getattr(p, "is_junction", lambda:False)(), "linked evidence")
    return p


def inventory(folder):
    check(direct(folder).is_dir(), "missing run")
    result = {}
    for path in folder.rglob("*"):
        if direct(path).is_dir():
            continue
        check(path.is_file() and path.suffix==".json", "unfinished or unknown checkpoint")
        result[path.relative_to(folder).as_posix()] = fingerprint(path)
    return result


def menu_digest(attribute, order):
    settings = MENU[attribute]
    if order=="reverse":
        settings = settings[::-1]
    props = {"domain":{"type":"string","enum":list(DOMAINS)}, "choice":{"type":"string","enum":list(settings)}}
    schema = dict(type="object", properties=props, required=["domain","choice"], additionalProperties=False)
    return digest(dict(type="json_schema",json_schema=dict(name="ActionChoice",strict=True,schema=schema)))


def charge(row, stage, capacity):
    check(row["stage"]==stage and HEX.fullmatch(row["key"]), "stage/key mismatch")
    check(row["cap"]==capacity and type(row["cap"])==type(capacity), "allowance changed")
    calls = row["http"]
    check(type(calls) is list and (capacity is None or len(calls)<=capacity), "transport cap")
    if row["error"] is not None:
        check(type(row["error"]) is str and row["error"] and row["value"] is None, "failed but returned data")
    else:
        check(row["value"] is not None and calls and calls[-1]["http"]==200, "unbacked success")
    check((capacity==0)==(row["error"]=="exhausted"), "incorrect exhaustion status")
    if row["error"]=="budget_during_edit":
        check(stage=="edit" and capacity==len(calls), "budget not actually used")
    limit = dict(read=160, extract=256, edit=1536)[stage]
    for call in calls:
        check(call["stage"]==stage and call["output_limit"]==limit, "unexpected stage/limit")
        check(HEX.fullmatch(call["body"]) and HEX.fullmatch(call["prompt_digest"]), "unsigned request")
        ms = call.get("ms",0)
        check(type(ms) in (float,int) and math.isfinite(ms) and ms>=0, "latency")
        for k in ("input","output"):
            v = call.get(k)
            check(v is None or (type(v) is int and v>=0), "bad token count")
        check((call.get("output") or 0)<=limit, "token ceiling exceeded")
    return calls


def cost(calls):
    total = len(calls)
    full = sum(type(c.get("input")) is int and type(c.get("output")) is int for c in calls)
    return dict(attempts=total, http_200=sum(c["http"]==200 for c in calls), complete_usage=full,
                unknown_usage=total-full, prompt=sum(c.get("input") or 0 for c in calls),
                output=sum(c.get("output") or 0 for c in calls),
                milliseconds=round(sum(c.get("ms",0) for c in calls),3))


def sumcost(rows):
    rows = list(rows)
    return {k:round(sum(row[k] for row in rows),9) for k in cost([])}


def expense(reference, got):
    for key, n in got.items():
        check(math.isclose(reference[key],n,rel_tol=1e-10,abs_tol=0.00001), "cost mismatch "+key)


def usage(calls, stated):
    c = cost(calls)
    totals = {k:c[k] for k in ("attempts","http_200","prompt","output")}
    totals.update(tokens_metered=c["complete_usage"], finish=dict(Counter(str(x.get("stop")) for x in calls)),
                  functions=dict(Counter(name for x in calls for name in x.get("functions",[]))),
                  http_seconds=round(sum(x.get("ms",0) for x in calls)/1000,3))
    check(digest(totals)==digest(stated), "aggregate differs from raw calls")
    return c


def counts_vs_report(actual, stated):
    for field in ("attempts","http_200","prompt","output","complete_usage"):
        check(actual[field]==stated[field], "published usage discrepancy")


def stops(calls):
    return dict(reasons=dict(Counter(str(x.get("stop")) for x in calls)),
                http_status=dict(Counter(str(x["http"]) for x in calls)),
                truncated=sum(x.get("stop")=="length" for x in calls))


def window_ends(arm, pre, readings):
    """Flush seven-session windows at early probes. Signal-only windows skip empty batches."""
    if arm not in (*RAW,*SIGNAL):
        return []
    ends = []
    for finish in sorted({*pre,99}):
        previous = max([0]+[c for c in pre if c < finish])
        stride = int(arm[-1])
        for begin in range(previous,finish,stride):
            stop = min(begin+stride,finish)
            if arm in RAW or any(r["reason"]=="eligible" for r in readings[begin:stop]):
                ends.append(stop)
    return ends


def check_edit(item, receipt, before):
    reason = receipt["error"]
    proposed = receipt["value"]
    if reason is None:
        if type(proposed) is not str or not proposed.strip():
            reason = "empty"
        elif len(proposed)>6144:
            reason = "over_capacity"
    after = before if reason else proposed
    check(item["failure"]==reason and item["attempted"]==len(receipt["http"]), "edit status mismatch")
    check(item["changed"] is (after!=before) and item["guide_size"]==len(after) and
          item["new_hash"]==digest(after), "failed edit changed guide")
    return after


def answer(row, item, attribute, order):
    check(row["key"]==item["key"] and 0<=item["guide_chars"]<=6144 and
          HEX.fullmatch(item["guide_sha"]), "unbound read")
    for call in row["http"]:
        check(call["schema_digest"]==menu_digest(attribute,order), "menu order/schema on wire")
    if row["error"] is not None:
        check(item["choice"] is None and item["domain"] is None, "failed read answered")
        return None
    val = row["value"]
    check(val==dict(choice=item["choice"],domain=item["domain"]) and val["domain"] in DOMAINS
          and val["choice"] in MENU[attribute], "unexpected choice protocol")
    return val["choice"]


def reconcile(result, indices, official):
    check(set(official["outcomes"])==set(ORDERS), "missing order")
    for order in ORDERS:
        release = official["outcomes"][order]
        check(release["choices"]==indices[order], "canonical index discrepancy")
        recomputed = {k:v for k,v in result["metrics"][order].items() if k not in ("changed","other")}
        check(digest(release["metrics"])==digest(recomputed), "single-order metric discrepancy")
    check(official["both_orders"]==result["both"]["counts"] and
          official["order_sensitive"]==result["unequal"], "intersection or order discrepancy")


def audit_job(folder, files, proof, report, budget, info, cutoffs):
    used, readers, owners, raw = set(), {}, defaultdict(set), {}

    def load(name):
        check(name in files, "missing registered file")
        used.add(name)
        return read(folder/name,files[name])

    def record(name, stage, cap):
        if name not in raw:
            raw[name] = load(name)
            charge(raw[name],stage,cap)
        return raw[name]

    config = load("config.json")
    check(config==report["run"] and config["sessions"]==99 and config["cap"]==budget, "configuration")
    confirmed = load("verified.json")
    signals = confirmed["readings"]
    check(len(signals)==99 and len(cutoffs)==33 and cutoffs[5:]==[99]*28, "missing history/probes")
    signal_files = [f"signals/{i:03}.json" for i in range(99)]
    extractions = [record(p,"extract",1) for p in signal_files]
    all_e = [c for row in extractions for c in row["http"]]
    usage(all_e,confirmed["usage"])
    check(set(proof["arms"])==set(report["algorithms"])==set(ARMS[budget]), "arm inventory")
    arms, logical = {}, {}
    bindings = {}
    for arm in ARMS[budget]:
        pred = load(arm+"/predictions.json")
        published = report["algorithms"][arm]
        ledger = proof["arms"][arm]
        check(pred["arm"]==arm and set(pred["outcomes"])==set(ORDERS), "prediction identity")
        needs = arm not in (*RAW,"none","fewshot") and not arm.startswith("log_")
        ext = usage(all_e if needs else [],pred["shared_extraction"])
        expense(ledger["extraction"],ext)
        no_calls = sum(not e["http"] for e in extractions) if needs else 0
        if needs:
            for name in signal_files:
                owners[name].add(arm)
        edits, failures, states = [], Counter(), {0:BASE}
        ends = [x["after"] for x in pred["updates"]]
        if arm=="pid_prompt":
            check(ends==sorted(set(ends)) and all(1<=i<=99 and signals[i-1]["reason"]=="eligible"
                                                  for i in ends), "ineligible pid edit")
        else:
            check(ends==window_ends(arm,cutoffs[:5],signals), "wrong batch or early flush")
        for item in pred["updates"]:
            cursor = item["after"]
            name = f"{arm}/edits/{cursor:03}.json"
            cap = 99-len(edits) if budget=="cap" else None
            row = record(name,"edit",cap)
            states[cursor] = check_edit(item,row,states[max(states)])
            owners[name].add(arm)
            no_calls += not row["http"]
            edits.extend(row["http"])
            if item["failure"] is not None:
                failures[item["failure"]]+=1
        editor = usage(edits,pred["editor"])
        counts_vs_report(editor,published["editor"])
        expense(ledger["editor"],editor)
        check(budget!="cap" or ext["attempts"]+editor["attempts"]<=99, "cap violated")
        check(dict(failures)==published["editor_errors"] and len(ends)==published["editor_windows"]
              and published["changes"]==sum(x["changed"] for x in pred["updates"]), "edit summary")
        check(ledger["editor_cap"]==(99 if budget=="cap" else None) and
              ledger["failed_edits"]==sum(failures.values()) and
              ledger["failed_extractions"]==sum(bool(e["error"]) for e in (extractions if needs else [])),
              "failure costs")
        selected, costs, read_stop = {}, {}, {}
        by_order = {}
        for order in ORDERS:
            branch = pred["outcomes"][order]
            picks, errors, calls, guides = [], [], [], []
            for j, (choice, attr) in enumerate(zip(branch["choices"],info["attributes"],strict=True)):
                key = choice["key"]
                check(type(key) is str and HEX.fullmatch(key), "bad read key")
                name = "reads/"+key+".json"
                row = record(name,"read",1)
                owners[name].add(arm)
                readers.setdefault(key,set()).add((j,order))
                binding = (attr,order,choice["guide_sha"],choice["guide_chars"])
                check(bindings.setdefault(key,binding)==binding, "cached reader used outside its menu/guide")
                calls.extend(row["http"])
                no_calls += not row["http"]
                picks.append(answer(row,choice,attr,order))
                guides.append((choice["guide_sha"],choice["guide_chars"]))
                if row["error"]:
                    errors.append([j,row["error"]])
                if arm in (*RAW,*SIGNAL,"none","pid_prompt"):
                    guide = states[max(k for k in states if k<=cutoffs[j])]
                    check(guides[-1]==(digest(guide),len(guide)), "future/wrong guide")
            by_order[order]=guides
            check(errors==branch["failures"] and len(errors)==ledger["failed_reads"][order],
                  "unaccounted failed read")
            check(digest(branch)==published["outcomes"][order]["digest"], "prediction export drift")
            costs[order] = usage(calls,branch["reader"])
            counts_vs_report(costs[order],published["outcomes"][order]["reader"])
            read_stop[order] = stops(calls)
            expense(ledger["readers"][order],costs[order])
            selected[order]=picks
        check(by_order["forward"]==by_order["reverse"], "menu changes the guide")
        result,indices = evaluate(info,selected)
        reconcile(result,indices,published)
        check(ledger["slots_without_http"]==no_calls, "unaccounted zero-request slots")
        logical[arm]=sumcost([ext,editor,*costs.values()])
        expense(ledger["logical"],logical[arm])
        arms[arm]=dict(result, windows=len(ends), editor_failures=dict(failures),
                       empty_http_slots=no_calls, logical=logical[arm],editor_stops=stops(edits),
                       reader_stops=read_stop, extraction_stops=stops(all_e if needs else []),
                       edit_http_per_window=[e["attempted"] for e in pred["updates"]],
                       reader_costs=costs, editor=editor, extraction=ext)
    check(used==set(files) and set(raw)==set(owners), "unallocated file")
    physical_calls = [c for row in raw.values() for c in row["http"]]
    physical = cost(physical_calls)
    counts_vs_report(physical,report["distinct_http_for_selected"])
    physical_parts = {name:cost(row["http"]) for name,row in raw.items()}
    for arm in arms:
        allocation = sumcost({k:v/len(owners[p]) for k,v in c.items()}
                             for p,c in physical_parts.items() if arm in owners[p])
        expense(proof["arms"][arm]["amortized"],allocation)
        arms[arm]["amortized"]=allocation
    expense(proof["physical"],physical)
    expense(proof["logical"],sumcost(logical.values()))
    return dict(arms=arms, physical=physical,logical=sumcost(logical.values()),
                physical_finish=dict(Counter(str(x.get("stop")) for x in physical_calls)),
                physical_status=dict(Counter(str(x["http"]) for x in physical_calls)),
                cached_read_files=len(readers),read_slots=66*len(arms),
                repeated_requests_on_multiple_positions=sum(len(v)>1 for v in readers.values()))
