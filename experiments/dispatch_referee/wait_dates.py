"""Enumerate source-level delivery calendars and exact audit-chain transcripts."""
from fractions import Fraction as F
from itertools import combinations, product

from .chains import simulate
from .wait_math import BITS, CASES, need

T = 256
CHAINS = {
    1: ((4, 3, 2, 1),),
    2: ((5, 3, 1), (6, 4, 2)),
    3: ((8, 4, 1), (7, 5, 2), (6, 3)),
}


def subsets(items):
    return (set(t) for size in range(len(items)+1) for t in combinations(items, size))


def calendar(k, first_common, visible):
    """Trace real dates, including all unseen dates and the common prefix."""
    w = 4-k
    need(0 <= w <= 4)
    used = set()
    for d, c in visible:
        need(1 <= d < first_common and c >= -w and d not in used, "date reused")
        used.add(d)
    later = [(d, d-5) for d in range(1, first_common) if d not in used]
    need(all(d <= k and c < -w for d, c in later))
    stable = [(d, d-1) for d in range(first_common, T+1)]
    schedule = visible+later+stable
    need(sorted(d for d, c in schedule) == list(range(1, T+1)))
    for d, c in schedule:
        source, delivery = T-d, T-c
        need(0 <= source < T and 1 <= delivery-source <= 5)
        need(max(0, delivery-5) <= source <= min(delivery-1, T-1))
    return tuple(sorted(visible))


def full(k, audit=False):
    n = CASES[k]
    common = n if audit else n+1
    initial = list(range(common-1, n-3, -1))
    extra = [set(), {n-3}, {n-4}] if k != 1 else [set()]
    seen = set()
    for picked in extra:
        first = (set(initial) | picked) if k != 1 else set()
        head = [(d, n-5) for d in first]
        left = set(range(1, common))-first
        for choice in (subsets([3, 4, 5]) if k == 3 else [set()]):
            mid = ({d for d in left if d >= 6} | choice) if k == 3 else set()
            remain = left-mid
            required = {d for d in remain if d > k}
            for last in subsets(remain-required):
                route = head+[(d, 2) for d in mid]+[(d, 0) for d in required | last]
                seen.add(calendar(k, common, route))
    return len(seen)


def decode(chain, path):
    """Symbols 0/1 mean old only; 2 means a pair. Re-enact the recipe."""
    events = dict(path)
    need(len(events) == len(path))
    held, sent = None, []
    for d in chain:
        if held is None:
            held = d
        else:
            c = d-1
            val = events.pop(c)
            sent.append((held, c))
            if val == 2:
                sent.append((d, c))
                held = None
            else:
                need(val in BITS)
                held = d
    need(not events)
    return sent


def chains(k):
    checks = routes = 0
    for g in range(1, CASES[k]+int(k == 1)):
        parts = [tuple(d for d in chain if d < g) for chain in CHAINS[k]]
        need(sorted(d for chain in parts for d in chain) == list(range(1, g)))
        support = []
        for chain in filter(bool, parts):
            need(chain[-1] <= k and all(d > k for d in chain[:-1]))
            law = simulate(chain, F(g, 64), (0,)*len(chain))
            need(sum(law.values()) == 1 and min(law.values()) > 0)
            for bits in product(BITS, repeat=len(chain)):
                need(simulate(chain, F(g, 64), bits) == law)
                checks += 1
            support.append([decode(chain, path) for path in law])
        for combined in product(*support):
            calendar(k, g, [pair for branch in combined for pair in branch])
            routes += 1
    return checks, routes


def known_sources():
    """The always-maximal delay rule is legal; all differing sources unseen."""
    for w in range(1, 5):
        k = 4-w
        for g in range(1, T+2):  # T+1 denotes absent audit
            peak_age = min(g, k+1)
            for d in range(1, T+1):
                s = T-d+5
                need((s <= T+w) == (d > k))
                if d < peak_age:
                    need(d < g and s > T+w)
    # Delayed reports after four days may still have multiple legal matchings.
    a, b = F(65, 128), F(63, 128)
    need(a-b == F(1, 64))
    same = lambda p, q: ((1-p)*(1-q), p*(1-q)+(1-p)*q, p*q)
    need(same(a, b) == same(b, a) and a != b)
    calendar(0, 3, [(2, 0), (1, 0)])
    # Continuing intake: check the four original two-bit couplings.
    for d in range(1, 5):
        x, y = F(5-d, 64), F(1+d, 64)
        need(2*x <= (F(1, 2)+x)*(F(1, 2)-y))
        old, new = T-d, T-d+4
        now = new+1
        need(now-old == 5 and now-new == 1 and now <= T+4 < new+5)


def main():
    known_sources()
    for k in CASES:
        original, critical = full(k), full(k, True) if k > 1 else 0
        checks, paths = chains(k)
        need((original, critical, checks, paths) == {
            1: (2, 0, 30, 29), 2: (12, 12, 48, 85), 3: (144, 144, 78, 253)
        }[k])
        print(dict(wait=4-k, original=original, critical=critical,
                   chain_corners_and_paths=(checks, paths)))
    print("known dates: 4 waits, 257 audit designs each; continuing pairs: 4")


if __name__ == "__main__":
    main()
