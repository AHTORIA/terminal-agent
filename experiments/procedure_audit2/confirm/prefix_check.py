"""Check the registered replay's prefix isolation with fabricated sessions.

Run in the locked LangMem environment. This calls only guide construction,
request rendering and schedule code. All observations and edit returns are
synthetic. There is no server, model inference, benchmark input or scoring.
"""
from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch


def offline(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.bind", "subprocess.Popen"}:
        raise RuntimeError("Offline only")


def blocked(*args, **kwargs):
    raise RuntimeError("No archive, server, label or model allowed")


if __name__ == "__main__":
    sys.addaudithook(offline)
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1]/"procedure_suite")]
from proof import PLAN, PIN, check, RAW_EDITS, FILTERED_EDITS
import suite

rp, obs, mp = suite.rp, suite.obs, suite.mp
CUTS = (1, 6, 7, 43, 98)
ATTR = ("verbosity", "tone_formality", "guidance_level", "reasoning_visibility")


def sample(index, alternate, *, accept_override=False):
    key = ATTR[index % len(ATTR)]
    options = mp.SETTINGS[key]
    setting = options[(index // len(ATTR) + alternate) % len(options)]
    token = ("ALTERNATE" if alternate else "ORIGINAL") + str(index)
    memory = "Please prepare the " + token + " example."
    negative = alternate and not accept_override
    session = mp.Session((
        dict(role="user", content=memory),
        dict(role="assistant", content=f"[action: {key}={setting}]\nHere is the example."),
        dict(role="user", content="Please stop doing that." if negative else "I prefer this style.")))
    reading = obs.Reading("professional", key, setting, "reject" if negative else "accept",
                          "unspecified", "eligible", memory)
    return obs.compact(session), reading


def probe(n):
    key = ATTR[(n-1) % len(ATTR)]
    return mp.Probe(n, "dialogue", key, mp.SETTINGS[key], "Please prepare the next example.")


def synthetic(arm, records, probes, q):
    views, readings = zip(*records)
    # A synthetic hash chain makes a changed editor input measurably affect
    # the next state. It does not emulate the actual optimizer's decisions.
    edits, state = [], {0: obs.BASE}
    for t, kind, payload in obs.schedule(arm, views, probes, readings):
        state[t] = rp.digest([state[max(state)], kind, payload])
        if t <= q.cutoff:
            edits.append((t, kind, state[t]))
    guide = rp.read_guide(arm, q, views, readings, state, 6144)
    reverse = replace(q, options=q.options[::-1])
    check(guide == rp.read_guide(arm, reverse, views, readings, state, 6144),
          "Guide changed with order for " + arm)
    keys = tuple(rp.digest(rp.focused.choose_call(p, guide, "menu")) for p in (q, reverse))
    check(keys[0] != keys[1], "Reversal did not change the request")
    return edits, guide, keys


def run():
    plan = suite.verified_plan(PLAN, PIN)
    records = tuple(sample(i, False) for i in range(99))
    changed = tuple(sample(i, True) for i in range(99))
    probes = tuple(map(probe, CUTS)) + tuple(
        mp.Probe(99, "dialogue", key, choices, "Another example.")
        for _ in range(2) for key, choices in mp.SETTINGS.items())
    arms = plan["arms"]
    counts = dict(conditions=len(arms), cutoffs=list(CUTS), paired_requests=0,
                  prefixes=0, positive_changes=0, positive_total=0, equivalent_rejections=0)
    for arm in arms:
        expected = arm not in RAW_EDITS | {"fewshot","none"} and not arm.startswith("log_")
        check(obs.needs_readings(arm) == expected, "Meter assumption differs from replay")
        check((arm in obs.LEARN+obs.CONTROLLED) == (arm in RAW_EDITS | FILTERED_EDITS),
              "Edit assumption differs from replay")
        for q in probes[:len(CUTS)]:
            n = q.cutoff
            baseline = synthetic(arm, records, probes, q)
            mutated = synthetic(arm, records[:n]+changed[n:], probes, q)
            # Future probe timings may also differ. Remove all later probes
            # except the end marker. The current cutoff must remain unchanged.
            shortened = synthetic(arm, records, tuple(p for p in probes if p.cutoff <= n or p.cutoff == 99), q)
            check(baseline == mutated == shortened, f"Future-dependent request in {arm} at {n}")
            counts["prefixes"] += 1
            counts["paired_requests"] += 2
            if arm == "last" and len(q.options) == 2:
                # Rejecting the other binary option leaves the same target.
                same = synthetic(arm, records[:n-1]+changed[n-1:n]+records[n:], probes, q)
                check(baseline == same, "Binary rejection should preserve the last target")
                counts["equivalent_rejections"] += 1
            if arm in ("last", "fewshot", "facts", "plain1", "log_last"):
                accepted = sample(n-1, True, accept_override=True)
                current = synthetic(arm, records[:n-1]+(accepted,)+records[n:], probes, q)
                counts["positive_total"] += 1
                counts["positive_changes"] += baseline[2] != current[2]
    check(counts["positive_changes"] == counts["positive_total"], "Insensitive positive controls")
    return counts


if __name__ == "__main__":
    with patch.multiple(mp, load=blocked, score=blocked, _records=blocked, _answer_index=blocked), \
            patch.multiple(rp, live=blocked, optimize=blocked, structured=blocked):
        print(json.dumps(run(), sort_keys=True))
