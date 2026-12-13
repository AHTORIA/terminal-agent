"""Hand-authored R21 arithmetic probes. No random worlds or reference labels."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter_ns

if __package__:
    from . import policy as p
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import policy as p

EMPTY = ((), ())
UP = (((0, 1),), ((True, (0,), 0),))
DOWN = (((0, 1),), ((False, (0,), 0),))
OTHER = (((1, 1),), ((False, (0,), 0),))
DIRECT = (((0, 1), (0, 0)), ((True, (0,), 0), (False, (1,), 1)))
CROSSED = (((0, 0), (0, 1)), ((False, (0,), 0), (True, (1,), 1)))
BURST = (((0, 1),)*4, ((True, (0,), 0), (True, (1,), 1)) + ((False, (2,), 2),)*6)
DIVERSE = (((0, 1),)*4, ((True, (0,), 0),)*2 + ((False, (1,), 1),)*2
           + ((False, (2,), 2),)*2 + ((False, (3,), 3),)*2)
FULL = (((0, 0), (1, 1), (1, 0), (1, 0), (1, 1)), (
    (True, (0,), 0), (False, (0, 1), 0), (True, (0, 1, 2), 1), (True, (1, 2, 3), None),
    (False, (2, 3, 4), None), (True, (3, 4), 4), (False, (3, 4), 4), (False, (4,), 4)))


def final(history, context=0):
    """Append a blank query point. Its content does not enter the forecast."""
    _, margins = p.measure(history+(EMPTY,))
    return {k: round(rows[-1][context], 8) for k, rows in margins.items()}


def latency():
    trace = (UP,)*32+(DOWN,)*40+(UP,)*40+(EMPTY,)
    _, margins = p.measure(trace)

    def delay(seq, start, sign):
        return next((t for t in range(1, 41) if sign*seq[start+t][0] > 0), None)

    return {k: [delay(seq, 32, -1), delay(seq, 72, 1)] for k, seq in margins.items()}


def silence():
    trace = (UP,)*12+(DOWN,)*3+(EMPTY,)*64
    panel = p._Panel()
    unguarded = []
    for day in trace:
        panel.observe(*day)
        unguarded.append(panel.scores()["r21x_ridge"][0])
    return {"before_gap": round(unguarded[14], 8),
            "internal_after_gap": round(unguarded[-1], 8),
            "reported_after_gap": final(trace)["r21x_ridge"]}


def repetition():
    _, values = p.measure((BURST,)*8+(EMPTY,))
    return {"discounted_mass_after_eight": {
                str(h): round(sum(2**(-j/h) for j in range(8)), 8) for h in p.HALVES},
            "first_eight_updates": {
                k: [round(v[0], 8) for v in values[k][1:]]
                for k in ("r21x_ridge", "r21x_ordered", "r21x_uncapped")}}


def ties():
    result = {}
    for key, period in (("up_first", (UP, DOWN)), ("down_first", (DOWN, UP))):
        choices, margins = p.measure(period*16+(EMPTY,))
        result[key] = {"action": choices["r21x_project"][-1][0],
                       "score": margins["r21x_project"][-1][0]}
    return result


def arithmetic():
    trials = {
        "fixed_slots": final((DIRECT,)*32),
        "crossed_slots": final((DIRECT, CROSSED)*16),
        "two_positive_sources_one_negative": final((BURST,)*8),
        "one_positive_source_three_negative": final((DIVERSE,)*8),
        "equal_counts_blocked": final((UP,)*16+(DOWN,)*16),
        "equal_counts_alternating": final((UP, DOWN)*16),
        "context1_without_observations": final((UP,)*16, 1),
        "context1_after_one_contradiction": final((UP,)*16+(OTHER,), 1),
        "single_contradiction": final((UP,)*32+(DOWN,)),
        "delay_sessions": latency(),
    }
    return {"scope": "hand-written visible tuples only, signed margins and delays, no accuracy",
            "silence": silence(), "repetition": repetition(), "project_ties": ties(), "methods": {
                method: {k: values[method] for k, values in trials.items()}
                for method in trials["fixed_slots"]}}


def bench():
    """Wall time per 64-session replay. Exclude startup, include all ten methods."""
    trace = (FULL,)*64
    for _ in range(2):
        p.measure(trace)
    elapsed = []
    for _ in range(21):
        start = perf_counter_ns()
        p.measure(trace)
        elapsed.append((perf_counter_ns()-start)/1e6)
    elapsed.sort()
    import tracemalloc
    tracemalloc.start()
    p.measure(trace)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(json.dumps({"timing": "64-session replay, 5 moves and 8 cues each, 10 methods",
                      "replays": len(elapsed), "p50_ms": elapsed[10], "p95_ms": elapsed[19],
                      "separate_python_peak_bytes": peak}))


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--check", action="store_true", help="Compare to the saved numerical report")
    args.add_argument("--bench", action="store_true", help="Also measure local replay wall time")
    opt = args.parse_args()
    summary = arithmetic()
    if opt.check:
        path = Path(__file__).with_name("probes.json")
        if json.loads(path.read_bytes()) != summary:
            raise SystemExit("R21 contrast mismatch")
        print("Verified R21 hand-written contrasts")
    else:
        print(json.dumps(summary, sort_keys=True, indent=2))
    if opt.bench:
        bench()


if __name__ == "__main__":
    main()
