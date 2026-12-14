"""Exact finite checks for the two-day anonymous feedback upper bound.

No model or optimization library is needed. All decisions use integers or Fraction.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations, product


def require(test, *context):
    if not test:
        raise ArithmeticError(context)


def weight(d):
    return 2*d/(1+d)


def advance(z):
    return z/(1-z)


def kernel_grid(n):
    """Enumerate honest dispatch kernels at one date, grouping by public outputs.

    Old and new success probabilities x/n,p/n. In each of the four input cells
    choose any integer mass, in units of 1/n², to send as a double. A single
    report must be the old one. The schedule sees neither a future bit nor arm.
    """
    buckets = defaultdict(list)
    for x, p in product(range(n+1), repeat=2):
        r00, r01, r10, r11 = (i*j for i in (n-x, x) for j in (n-p, p))
        for d00, d01, d10, d11 in product(*(range(t+1) for t in (r00, r01, r10, r11))):
            zero = r00+r01-d00-d01
            one = r10+r11-d10-d11
            key = zero, one, d00, d01+d10, d11
            buckets[key].append((x, p, r01-d01, r11-d11))
    return buckets


def step(n=6):
    counts = Counter()
    low_u, low_v = defaultdict(dict), defaultdict(dict)
    for key, choices in kernel_grid(n).items():
        s0, s1, *_ = key
        counts["kernels"] += len(choices)
        counts["public"] += 1
        for first, second in combinations(choices, 2):
            # Orient the current gap to be nonnegative. Keep both signs of
            # the old gap, including the case where that gap cancels it.
            if first[1] < second[1]:
                first, second = second, first
            xp, p, t0, t1 = first
            xm, q, y0, y1 = second
            c, d = xp-xm, p-q
            z0, z1 = t0-y0, t1-y1
            require(z0+z1 == n*(c+d) and s0+s1 <= n*(n-abs(c)))
            counts["pairs"] += 1
            if c < 0:
                counts["opposed"] += 1
            if c+d > 0:
                require(any(s and z*(n-abs(c)) >= s*(c+d)
                            for s, z in ((s0, z0), (s1, z1))))
            elif c:
                require(sum(key[2:]) > 0)
            if min(c, d) <= 0:
                continue
            counts["positive"] += 1
            require(xm > 0 and xp < n and min(s0, s1, z0, z1) > 0)
            require(s1-y1 >= z1 and t0 >= z0)
            u, v = F(c, xp), F(c, n-xm)
            u0, v1 = F(z0, t0), F(z1, s1-y1)
            require(u0*p >= d+(n-q)*advance(v))
            require(v1*(n-q) >= d+p*advance(u))
            require(u*v >= weight(F(c, n))**2)
            # The worst pairing of two histories uses the smaller values
            # of u0 and v1 independently at a fixed input v or u.
            left, right = low_u[p, q], low_v[p, q]
            left[v] = min(u0, left.get(v, u0))
            right[u] = min(v1, right.get(u, v1))
    # Also enumerate no-old-item starts with any legal immediate release.
    for p, q in combinations(range(n+1), 2):
        for sent1, sent0 in product(range(p+1), range(n-q+1)):
            left = n-sent1-sent0
            c = F(q-p, left)
            require(1 >= c >= F(q-p, n) > 0)
            require(c*c >= weight(c)**2*F(q-sent1, left)*F(n-p-sent0, left))
            counts["empty"] += 1
    for (p, q), left in low_u.items():
        w = weight(F(p-q, n))
        for (v, u0), (u, v1) in product(left.items(), low_v[p, q].items()):
            # sqrt(t) >= w+sqrt(r)/(1-sqrt(r)), without rounded square roots.
            r, t = u*v, u0*v1
            b = t*(1+r)-w*w-(1-w)**2*r
            delta = b*b-4*(t+w*(1-w))**2*r
            require(0 < r < 1 and 0 < t <= 1 and b >= 0 and delta >= 0)
            if not delta:
                require(p+q == n and u == v)
                counts["equality"] += 1
            counts["two_paths"] += 1
    require(min(counts[k] for k in ("two_paths", "positive", "opposed", "equality")) > 0)
    print("kernel grid", n, dict(counts), flush=True)


def ratio_grid(n=48):
    """Cross the two distinct histories in (3) without reconstructing kernels."""
    stats = Counter()
    for q, p in combinations(range(n+1), 2):
        b, d = n-q, p-q
        for i in range(1, n):
            # Minimal next V at input U=i/n.
            x, y = d*(n-i)+p*i, b*(n-i)
            if x > y:
                break
            for j in range(1, n):
                # Minimal next U at input V=j/n.
                z, t = d*(n-j)+b*j, p*(n-j)
                if z > t:
                    break
                # Scale the preceding square-root test to integers.
                top, bottom = x*z, y*t
                first = top*(n+d)**2
                c = first*(n*n+i*j)-bottom*((2*d*n)**2+(n-d)**2*i*j)
                k = first+bottom*2*d*(n-d)
                rem = c*c-4*n*n*i*j*k*k
                require(c >= 0 and rem >= 0)
                require((rem == 0) == (p+q == n and i == j))
                stats["pairs"] += 1
                if p+q != n and i != j:
                    stats["both_unequal"] += 1
                if not rem:
                    stats["sharp"] += 1
                if x == y or z == t:
                    stats["boundary"] += 1
    print("ratio grid", n, dict(stats), flush=True)


def initialization(n=64):
    stats = Counter()
    # Here d, k, D are integers in units 1/n. The domain is deliberately
    # wider than the set reachable under the drift bound.
    for d in range(1, n+1):
        for k in range(n-d+1):
            for D in range(1, n):
                a = F(max(0, d+k-D), n-D)
                b = F(max(0, d-k+D), n-D)
                if max(a, b) > 1:
                    stats["outside"] += 1
                    continue
                if D <= k:
                    require(a > F(d, n))
                    stats["direct"] += 1
                    continue
                surplus = weight(a)+weight(b)-2*weight(F(d, n))
                require(surplus >= 0 and (not k or surplus > 0))
                stats["averaged"] += 1
                if not a:
                    stats["reset"] += 1
                if not surplus:
                    require(not k and D == d)
                    stats["sharp"] += 1
    print("initial grid", n, dict(stats), flush=True)


def backwards(y, future):
    # Invert W(d)+f(z)=u directly, without the closed form in the proof.
    margin = future-weight(y)
    if margin < 0:
        return None
    z = margin/(1+margin)
    require(0 <= z < 1 and weight(y)+advance(z) == future)
    return z


def backward_grid(n=64, length=7):
    """Compare all midpoint triples on arithmetic profiles with varying slope."""
    stats = Counter()
    for m in range(1, length+1):
        for step_size in range(n):
            last_start = n-(m-1)*step_size
            if last_start < 1:
                break
            if m == 1 and step_size:
                continue
            caps = [None]
            for start in range(1, last_start+1):
                z = F(1)
                for j in reversed(range(m)):
                    z = backwards(F(start+j*step_size, n), z)
                    if z is None:
                        break
                if z is None:
                    stats["infeasible"] += 1
                else:
                    require(len(caps) == start)
                    if len(caps) > 1:
                        require(z < caps[-1])
                    caps.append(z)
                    stats["feasible"] += 1
            for center in range(1, len(caps)):
                for k in range(1, min(center, len(caps)-center)):
                    gap = 2*caps[center]-caps[center-k]-caps[center+k]
                    require(gap >= 0 and (m == 1 or gap > 0))
                    stats["midpoints"] += 1
                    if step_size == 0:
                        stats["zero_drift"] += 1
                    if not gap:
                        stats["affine"] += 1
    print("backward grid", n, dict(stats), flush=True)


if __name__ == "__main__":
    step()
    ratio_grid()
    initialization()
    backward_grid()
