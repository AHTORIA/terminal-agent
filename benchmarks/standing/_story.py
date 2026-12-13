"""Synthetic authoring ledger. Gold is compiled from author events, never user text."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

BJT = timezone(timedelta(hours=8))


def start(slot, value):
    return ("base", slot, value, None)


def once(slot, value):
    return ("once", slot, value, None)


def lease(slot, value, until):
    return ("lease", slot, value, until)


def correct(slot, value):
    return ("correct", slot, value, None)


def undo(slot):
    return ("undo", slot, None, None)


def cancel(slot):
    return ("cancel", slot, None, None)


def clear(slot):
    return ("clear", slot, None, None)


def require(condition, why):
    if not condition:
        raise ValueError(why)


class Story:
    def __init__(self, day, family, kind, slot, tag):
        self.zero = datetime.fromisoformat(day).replace(tzinfo=BJT)
        self.slot = slot
        self.family = family
        self.kind = kind
        self.key = "/".join((family, kind, slot, str(tag)))
        self.events = []

    def at(self, minute, text, *actions, reopen=False):
        require(not self.events or minute > self.events[-1][0], "chronology")
        require(type(minute) is int and minute >= 0 and text.strip() == text and text, "input")
        require(len({x[1] for x in actions}) == len(actions), "one directive per slot")
        self.events.append((minute, text, reopen or not self.events, tuple(actions)))
        return self

    def stamp(self, minute):
        return (self.zero + timedelta(minutes=minute)).isoformat(timespec="seconds")

    def render(self):
        base, limited, turns = {}, {}, []
        for minute, text, reopen, actions in self.events:
            for slot, stack in limited.items():
                stack[:] = [(v, stop) for v, stop in stack if minute < stop]
            transient = {}
            acknowledged = False
            for kind, slot, value, until in actions:
                b = base.setdefault(slot, [])
                t = limited.setdefault(slot, [])
                if kind == "base":
                    b.append(value)
                elif kind == "lease":
                    require(until > minute, "invalid authorization")
                    t.append((value, until))
                elif kind == "once":
                    transient[slot] = value
                elif kind == "undo":
                    require(len(b) >= 2, "nothing to restore")
                    b.pop()
                    acknowledged = True
                elif kind == "cancel":
                    require(t, "no live authorization")
                    t.pop()
                    acknowledged = True
                elif kind == "correct":
                    require(b and b[-1] != value, "not a correction")
                    b[-1] = value
                    acknowledged = True
                elif kind == "clear":
                    require(b or t, "no settings to forget")
                    t.clear()
                    b.clear()
                    acknowledged = True
                else:
                    raise ValueError("unexpected event")
            current = {s:b[-1] for s,b in base.items() if b}
            timed = {s:dict(value=t[-1][0], until=self.stamp(t[-1][1])) for s,t in limited.items() if t}
            active = {**current, **{s:v["value"] for s,v in timed.items()}, **transient}
            state = dict(active=active, base=current, timed=timed, corrected=acknowledged)
            turns.append(dict(text=text, now=self.stamp(minute), new_session=reopen, expected=state))
        require(len(turns) >= 3 and any(t["new_session"] for t in turns[1:]), "missing delayed probe")
        return dict(id=self.key, family=self.family, kind=self.kind, slot=self.slot, turns=turns)
