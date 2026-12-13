"""Same observation sequences for the external and disputed-scope controls."""
from core.disputed_style import StyleLedger
from implicit_control import policy as competitor
from mempabench import SETTINGS

VARIANTS=("k_scope0","k_advice","k_commit","k_carry","k_advice_fast","k_scope0_fast")
ARMS=(*competitor.ARMS,"ix_request",*VARIANTS)


def typed(readings,arm):
    if arm in competitor.ARMS:
        return competitor.typed(readings,arm)
    if arm=="ix_request":
        return competitor.requests_only(readings)
    if arm not in VARIANTS:
        raise ValueError("Unknown style control")
    history={}
    for r in readings:
        if not r.usable or r.scope=="temporary":
            continue
        if (r.domain not in ("professional","personal","unclear") or r.scope not in ("standing","unspecified")
                or r.setting not in SETTINGS.get(r.attribute,()) or r.stance not in ("request","accept","reject")):
            raise ValueError("Malformed observation")
        key=("any" if r.domain=="unclear" else r.domain,r.attribute)
        if key not in history:
            history[key]=StyleLedger(SETTINGS[r.attribute],budget=int(arm not in ("k_scope0","k_scope0_fast")),
                                      hazard=1/8 if arm.endswith("_fast") else 1/24)
        ledger=history[key]
        if r.stance=="request":
            ledger.reset(r.setting)
        else:
            ledger.observe(r.setting,r.stance=="accept")
    selected={"k_commit":"commit","k_carry":"incumbent"}.get(arm,"advise")
    result={}
    for key,ledger in history.items():
        choice=getattr(ledger.recommend(),selected)
        if choice:
            result[key]=choice
    return result
