"""R30 independent checks and deterministic freeze. Private to the benchmark author."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
import api
import _dev
import _sealed

FILES = ("PROTOCOL.md", "api.py", "_story.py", "_dev.py", "_sealed.py",
         "_qa.py", "_judge.py", "_checks.py", "_empty.py")
LOCK = HERE / "freeze.json"


def check(cond, message):
    if not cond:
        raise ValueError(message)


def sha(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def packed(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def digest(x):
    return sha256(packed(x)).hexdigest()


def stamp(day, minute):
    return (day + timedelta(minutes=minute)).isoformat(timespec="seconds")


def reconstruct(story, index):
    """Rescan the prefix from scratch. No incremental stacks or parser."""
    prefix = story.events[:index+1]
    query = prefix[-1][0]
    epoch = datetime.fromisoformat(story.stamp(0))
    history = defaultdict(list)
    for t, _, _, ops in prefix:
        for kind, slot, value, until in ops:
            history[slot].append((t, kind, value, until))
    prior, timed, active = {}, {}, {}
    for slot, items in history.items():
        cleared = max((t for t, k, _, _ in items if k == "clear"), default=-1)
        items = [item for item in items if item[0] > cleared]
        excluded = set()
        for t, k, _, _ in items:
            if k in ("undo", "correct", "cancel"):
                # Use the interval at the moment of cancellation, not at query time.
                candidates = [at for at, mode, _, stop in items if at < t and at not in excluded
                              and (mode == "lease" and stop > t if k == "cancel" else mode in ("base", "correct"))]
                check(candidates, "correction without referent")
                excluded.add(max(candidates))
        facts = [e for e in items if e[0] not in excluded]
        permanent = [e for e in facts if e[1] in ("base", "correct")]
        intervals = [e for e in facts if e[1] == "lease" and query < e[3]]
        current = [e for e in facts if e[1] == "once" and e[0] == query]
        if permanent:
            prior[slot] = max(permanent)[2]
        if intervals:
            chosen = max(intervals)
            timed[slot] = dict(value=chosen[2], until=stamp(epoch, chosen[3]))
        choices = current or intervals or permanent
        if choices:
            active[slot] = max(choices)[2]
    acknowledged = any(op[0] not in {"base", "once", "lease"} for op in prefix[-1][-1])
    return dict(active=active, base=prior, timed=timed, corrected=acknowledged)


def bound(cases, first=False, balanced=False):
    """Best full-trajectory accuracy of a lookup using all clocks, optionally the first input."""
    classes = defaultdict(Counter)
    for row in cases:
        seq = row["turns"]
        signature = (tuple((t["now"], t["new_session"]) for t in seq), seq[0]["text"] if first else None)
        classes[signature][digest([t["expected"] for t in seq])] += 1
    if balanced:
        check(all(2*max(h.values()) <= sum(h.values()) for h in classes.values()), "clock alone identifies labels")
    return sum(max(h.values()) for h in classes.values())


def verify(source, counts):
    authored = list(source.stories())
    cases = source.build()
    check(len(authored) == len(cases) == counts[0], "missing trajectories")
    check(len(set(r["id"] for r in cases)) == len(cases), "repeated IDs")
    prefixes, trajectories = {}, set()
    roles, pairs = Counter(), defaultdict(set)
    turns = reopen = ack = ack_neg = 0
    for story, row in zip(authored, cases, strict=True):
        check(story.key == row["id"] and len(story.events) == len(row["turns"]), "wrong pairing")
        roles[row["family"]] += 1
        history = []
        for i, t in enumerate(row["turns"]):
            check(set(t) == {"text", "now", "new_session", "expected"}, "unexpected input fields")
            state = api.validate(t["expected"])
            check(reconstruct(story, i) == state, "interval replay mismatch")
            key = tuple((k, t[k]) for k in ("text", "now", "new_session"))
            history.append(key)
            check(prefixes.setdefault(tuple(history), state) == state, "identical inputs with different outcomes")
            turns += 1
            reopen += int(i > 0 and t["new_session"])
            ack += int(state["corrected"])
            ack_neg += int(not state["corrected"])
        trajectories.add(tuple(history))
        if row["family"] in {"desk", "voice"} and row["kind"] in {"base", "once", "lease"}:
            slot = row["slot"]
            old, new = [t["expected"]["active"][slot] for t in row["turns"][:2]]
            pairs[row["kind"], slot].add((old,new))
    check(len(trajectories) == len(cases) and turns == counts[1], "duplicate or lost trajectories")
    check(len(pairs) == 12 and all(len(v) == 4 for v in pairs.values()), "failed full crossing")
    return cases, dict(trajectories=len(cases), turns=turns, reopen=reopen, correction=ack,
                       other=ack_neg, families=dict(roles), unique_prefixes=len(prefixes),
                       clock_lookup_upper=bound(cases), clock_initial_lookup_upper=bound(cases, True, source is _sealed),
                       data_sha256=digest(cases))


def normalized(cases):
    return {re.sub(r"[^\u4e00-\u9fff]", "", t["text"]) for row in cases for t in row["turns"]}


def overlap(left, right, n):
    def grams(texts):
        return {s[i:i+n] for s in texts for i in range(len(s)-n+1)}
    return len(grams(left) & grams(right))


def witnesses(cases):
    """Scorer sensitivity, not candidate policies. These mutations use reference values."""
    results = {}
    for mode in ("empty", "permanent", "temporary", "never_ack", "loss_of_session"):
        rows = iter(cases)

        class Mutation:
            def __init__(self):
                self.turns = enumerate(next(rows)["turns"])

            def step(self, **_):
                i, turn = next(self.turns)
                p = turn["expected"].copy()
                if mode == "permanent":
                    p.update(base=p["active"], timed={})
                elif mode == "temporary":
                    p.update(base={}, timed={})
                elif mode == "never_ack":
                    p.update(corrected=False)
                elif mode == "empty" or (mode == "loss_of_session" and i and turn["new_session"]):
                    p.update(base={}, timed={}, active={}, corrected=False)
                return p

        scores = api._score(cases, Mutation)
        results[mode] = dict(strict=scores["strict"]["correct"], joint=scores["joint"]["correct"],
                             reopen=scores["reopen"]["correct"], active=scores["fields"]["active"]["correct"],
                             extra=scores["extra_state"]["count"], missing=scores["missing_state"]["count"])
    return results


def report():
    dev, d = verify(_dev, (168,888))
    test, t = verify(_sealed, (264,1712))
    check(not (d["families"].keys() & t["families"].keys()), "source family crossover")
    a, b = normalized(dev + api.fixture()), normalized(test)
    common = len(a & b)
    grams = {str(n):overlap(a,b,n) for n in (5,6,7)}
    check(not common and not grams["7"], "phrase overlap across splits")
    return dict(format="r30-v1", dev=d, test=t, witnesses=witnesses(test), exact_normalized_overlap=common,
                cross_split_hanzi_ngram_types=grams, files={name:sha(HERE / name) for name in FILES})


def check_files():
    frozen = json.loads(LOCK.read_bytes())
    check({name:sha(HERE / name) for name in FILES} == frozen["files"], "frozen source mismatch")
    return frozen


if __name__ == "__main__":
    if sys.argv[1:] == ["--freeze"]:
        data = report()
        with LOCK.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, ensure_ascii=False, sort_keys=True, indent=2)
            f.write("\n")
    elif sys.argv[1:]:
        raise SystemExit("Expected no arguments for verification")
    check(check_files() == report(), "frozen data mismatch")
    print("Verified R30", sha(LOCK))
