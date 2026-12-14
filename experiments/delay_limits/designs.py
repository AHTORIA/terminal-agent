"""Independent checks of deadlines, distributional transfers and audit gaps."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import prod

if not __debug__:
    raise RuntimeError("Verification requires assertions.")
BITS = (0, 1)
V = F(1, 64)
HALF = F(1, 2)
PAIRS = tuple(product(BITS, repeat=2))
MIX = ((0, 1), (1, 0))


def timing():
    """Enumerate slot occupancies, including deferred and replacement items."""
    head = {11: 6, 10: 6, 9: 6}
    # Each emission is (source age, day before T).
    starts = []
    for i, j in ((8, 7), (7, 8)):
        for helper in (None, 4):
            starts.append(([ (i, 6), (j, 3) ]+([] if helper is None else [(helper, 3)]), None))
    for helper in (None, 4, 3):
        starts.append(([(8, 6), (7, 2)]+([] if helper is None else [(helper, 2)]), None))
    for helper in (None, 4, 3, 6, 5):
        starts.append(([(8, 3), (7, 2)]+([] if helper is None else [(helper, 2)]),
                       helper if helper in (6, 5) else None))
    for i, j in ((7, 4), (4, 7)):
        for end in ([], [(3, 2)]):
            starts.append(([(8, 3), (i, 3), (j, 2)]+end, None))

    schedules = 0
    for first, moved in starts:
        x, y = (3 if d == moved else d for d in (6, 5))
        tails = [[(x, 1), (y, 0)]+extra for extra in ([], [(2, 0)], [(1, 0)])]
        for i, j in ((y, 2), (2, y)):
            for extra in ([], [(1, 0)]):
                tails.append([(x, 1), (i, 1), (j, 0)]+extra)
        for last in tails:
            emitted = list(head.items()) + first + last
            counts = Counter(d for d, _ in emitted)
            assert all(counts[d] == 1 for d in range(5, 12))
            assert all(n == 1 for n in counts.values())
            for d in range(1, 5):
                if d not in counts:
                    emitted.append((d, d-5))  # past the observation horizon
            assert sorted(d for d, _ in emitted) == list(range(1, 12))
            assert all(1 <= d-c <= 5 for d, c in emitted)
            schedules += 1
    return schedules


def waiting_schedules():
    """Exhaust date assignments in the waiting and shorter-prefix variants."""
    def subsets(seq):
        return [set(d for d,use in zip(seq,bits) if use)
                for bits in product(BITS, repeat=len(seq))]

    visited = 0
    for k,n in ((1,5),(2,8),(2,7),(3,10),(3,9)):
        w = 4-k
        first = 5 if k==3 else 3
        # First and, where needed, intermediate batch.
        starts = [{d:first for d in range(first+3,n+1)}]
        if k >= 2:
            starts += [dict(starts[0] | {d:first}) for d in (first+1,first+2)]
        else:
            starts = [{}]
        for prefix in starts:
            due = {d for d in range(6,n+1) if d not in prefix}
            choices = subsets((3,4,5)) if k==3 else [set()]
            for extra in choices:
                partial = prefix | {d:2 for d in due | extra}
                optional = set(range(1,k+1)) - partial.keys()
                for late in subsets(sorted(optional)):
                    sent = {d:partial.get(d,0 if d>k or d in late else d-5)
                            for d in range(1,n+1)}
                    assert all(1 <= d-c <= 5 for d,c in sent.items())
                    assert all(c>=0 or (c < -w and d<=k) for d,c in sent.items())
                    visited += 1
    return visited


def transfer_units():
    """Test the linear identities on each basis measure of the 4-cell simplex."""
    for s, basis in product(BITS, PAIRS):
        t = 1-s
        ss, tt = (s, s), (t, t)
        p = {b: F(b == basis) for b in PAIRS}
        mixed = Counter({ss: F(1)})
        mixed[ss] -= 1-p[ss]
        for b in MIX:
            mixed[b] += p[b]+p[tt]/2
            mixed[b] -= p[tt]/2
            mixed[tt] += p[tt]/2
        assert dict(mixed) == p
    return 8


def relay(chain, amplitude):
    """For every independent input corner string, compare public transcripts.

    A transcript is the sequence of sign counts by calendar day. The order
    within each count cell is an independent uniform permutation. Hidden
    states retain only the actual sign of the outstanding item.
    """
    h = [HALF+max(0, amplitude-d*V) for d in chain]
    assert chain[-1] < 5 and all(1 <= i-j <= 4 for i, j in zip(chain, chain[1:]))
    ref = None
    for favored in product(BITS, repeat=len(chain)):
        probs = [a if b else 1-a for a, b in zip(h, favored)]
        laws = {(): (F(1), None, None, None)}
        for i, q in enumerate(probs):
            nxt = {}
            for history, (mass, p, lo, hi) in laws.items():
                if p is None:
                    nxt[history] = (mass, q, 1-h[i], h[i])
                    continue
                assert 0 < lo <= p <= hi < 1
                plus = (p-lo)/(p*(1-q))
                minus = (hi-p)/((1-p)*q)
                assert 0 <= plus <= 1 and 0 <= minus <= 1
                # For each realized pair, either send both or just the older.
                both = F(0)
                single = {x: Counter() for x in BITS}
                for x, y in PAIRS:
                    weight = (p if x else 1-p)*(q if y else 1-q)
                    send = 0 if x == y else (plus if x else minus)
                    both += weight*send
                    single[x][y] += weight*(1-send)
                day = chain[i]-1
                if both:
                    nxt[history+((day, 2),)] = mass*both, None, None, None
                for x in BITS:
                    prob = sum(single[x].values())
                    lower = 1-h[i] if x else 1-h[i]*(1-lo)/(1-hi)
                    upper = h[i]*hi/lo if x else h[i]
                    posterior = single[x][1]/prob
                    assert lower <= posterior <= upper
                    nxt[history+((day, x),)] = mass*prob, posterior, lower, upper
            laws = nxt
        now = {key: row[0] for key, row in laws.items()}
        assert sum(now.values()) == 1 and (ref is None or ref == now)
        ref = now
    return 2**len(chain)


def audits():
    groups = ((10, 7, 3), (9, 8, 4), (6, 2), (5, 1))
    count = 0
    for gap in range(1, 12):
        chains = [tuple(d for d in ch if d < gap) for ch in groups]
        assert sorted(d for ch in chains for d in ch) == list(range(1, gap))
        count += sum(relay(ch, V*gap) for ch in chains if ch)
    # A short independent improvement over the original 9/32 construction.
    chains = ((11, 10, 7, 3),) + groups[1:]
    count += sum(relay(ch, F(91, 512)) for ch in chains)
    # Continuing to admit new anonymous sources while waiting four days.
    for d in range(1, 5):
        old = (5-d)*V
        helper = (1+d)*V
        assert 2*old <= (HALF+old)*(HALF-helper)
    return count


if __name__ == "__main__":
    print("valid full slot schedules:", timing())
    print("possible waiting schedules:", waiting_schedules())
    print("basis identities:", transfer_units())
    print("audit and relay corner checks:", audits())
