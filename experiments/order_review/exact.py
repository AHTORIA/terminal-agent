"""R19 review. Two synthetic binary rows, exact rational arithmetic, no project imports."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product
import json
from math import comb, prod
from pathlib import Path


def fibers(left, right):
    groups = defaultdict(list)
    for bits in product((0, 1), repeat=left + right):
        a, b = bits[:left], bits[left:]
        col = tuple((a[j] if j < left else 0) + (b[j] if j < right else 0)
                    for j in range(max(left, right)))
        groups[sum(a), sum(b), col].append((a, b))
    return groups


def varying(table):
    a, b = table
    positions = [j for j, (u, v) in enumerate(zip(a, b)) if u != v]
    return positions, sum(a[j] for j in positions)


def factorization():
    """Enumerate complete laws on two unequal rows. Position priors fixed before observation."""
    g1 = ((1, -1), ((F(3, 4), 0), (F(1, 5), F(1, 2)), (F(2, 3), 0), (0, F(1, 2))))
    g2 = ((-1, 1), ((F(3, 4), 0), (F(1, 4), F(1, 2)), (F(1, 5), F(1, 2))))
    theta = F(13, 25)
    groups = fibers(4, 3)
    rates = (F(), F(1, 2), F(1))
    # Arbitrary past-only position odds, shared over both visits.
    odds = (F(1, 3), F(7, 5), F(1), F(5, 3))
    evidence, separate_tables, normalizations = 0, 0, 0
    for x1, x2 in product((-1, 1), repeat=2):
        mass, row_total, cell_total = {}, Counter(), Counter()
        for key, group in groups.items():
            for pair in group:
                w = kernel(g1, pair[0], x1, theta) * kernel(g2, pair[1], x2, theta)
                mass[pair] = w
                row_total[key[:2]] += w
                cell_total[key] += w
        total = sum(mass.values())
        sums = Counter()
        for key, group in groups.items():
            r1, r2, c = key
            b0 = (len(group) * prod(u**j for u, j in zip(odds, c))
                  / (elementary(odds, r1) * elementary(odds[:3], r2)))
            d0 = F(1, 5*4)
            b = cell_total[key] / row_total[r1, r2]
            d = row_total[r1, r2] / total
            for table in group:
                a = mass[table] / cell_total[key]
                if a*b*d != mass[table]/total or a*b != mass[table]/row_total[r1, r2]:
                    raise AssertionError("G or H endpoint mismatch")
                for s, u in product(rates, repeat=2):
                    sums[s, u] += a * ((1-s)*b+s*b0) * ((1-u)*d+u*d0)
                separate_tables += 1
            evidence += 1
        if len(sums) != 9 or any(w != 1 for w in sums.values()):
            raise AssertionError("Paired joint law failed to normalize")
        normalizations += len(sums)
    return {"complete_laws": normalizations, "state_fibers": evidence, "state_tables": separate_tables}


def time_clock():
    """A shared two-day state and a state updated between days are distinct controls."""
    k = F(19, 25) * F(13, 25)
    h = F(1, 5)
    def step(p):
        return (1-h)*p + h/2
    def update(p, coeff):
        return p*(1+coeff) / (p*(1+coeff)+(1-p)*(1-coeff))
    report = {}
    for method, coef in [("G", k), ("H_balanced_two_signs", 2*k/(1+k*k))]:
        prior = F(1, 2)
        paired = step(step(update(update(prior, coef), -coef)))
        daily = step(update(step(update(prior, coef)), -coef))
        # Explicit sum over a path x1 -> x2, using the actual transition before row two.
        raw = Counter()
        for i, j in product((-1, 1), repeat=2):
            trans = (1-h if i == j else 0) + h/2
            raw[j] += prior * trans * (1+coef*i) * (1-coef*j)
        path = step(raw[1] / sum(raw.values()))
        if daily != path or not daily < paired == prior:
            raise AssertionError("Transition clock witness failed")
        report[method] = {"paired": paired, "daily": daily, "pair_with_transition": path}
    return report


def normalize(weights):
    total = sum(weights)
    return tuple(w / total for w in weights)


def assignments(graph):
    """A row holds the sign of each action under x=+1, plus one weight vector per cue."""
    _, links = graph
    for chosen in product(*([None] + [i for i, w in enumerate(row) if w] for row in links)):
        real = [i for i in chosen if i is not None]
        if len(real) != len(set(real)):
            continue
        yield chosen, prod((1 - sum(row)) if i is None else row[i] for row, i in zip(links, chosen))


def kernel(graph, y, x, theta):
    actions, _ = graph
    return sum(weight * prod(1 + theta*x*actions[i]*(2*y[j]-1)
                             for j, i in enumerate(c) if i is not None)
               for c, weight in assignments(graph))


def means(graph):
    """Sign-free neutral association marginals times action signs."""
    actions, links = graph
    numerators = [F()] * len(links)
    z = F()
    for c, weight in assignments(graph):
        z += weight
        for j, i in enumerate(c):
            if i is not None:
                numerators[j] += actions[i] * weight
    return [v / z for v in numerators]


def law(graphs, group, x, theta):
    return normalize([prod(kernel(g, y, x, theta) for g, y in zip(graphs, table))
                      for table in group])


def elementary(values, k):
    coefficients = [F(1)] + [F()] * k
    for v in values:
        for r in range(k, 0, -1):
            coefficients[r] += coefficients[r-1] * v
    return coefficients[k]


def independent(group, mu, theta):
    idx, k = varying(group[0])
    odds = lambda sign: (1 + theta*sign) / (1 - theta*sign)
    h = {j: odds(mu[0][j]) / odds(mu[1][j]) for j in idx}
    denom = elementary(h.values(), k)
    return tuple(prod(h[j] for j in idx if a[j]) / denom for a, _ in group)


def check_score_and_normalizer():
    """Check first-order score, Fisher information and elementary-symmetric normalizer."""
    a = ((1, -1), ((F(2, 3), 0), (F(1, 3), F(1, 4)), (0, F(1, 2)), (F(1, 4), F(1, 3))))
    b = ((-1, 1), ((F(2, 3), 0), (F(1, 2), F(1, 4)), (0, F(1, 3)), (F(1, 3), F(1, 4))))
    checks, informative, tables = 0, 0, 0
    for graphs in ((a, b), (a, (b[0], b[1][:-1])), (a, a)):
        mu = [means(g) for g in graphs]
        theta = F(13, 25)
        # Derive the derivative via matching enumeration, independent of the marginal formula.
        def derivative(graph, y):
            a, _ = graph
            return sum(w * sum(a[i]*(2*y[j]-1) for j, i in enumerate(c) if i is not None)
                       for c, w in assignments(graph)) / kernel(graph, y, 1, F())
        for group in fibers(len(mu[0]), len(mu[1])).values():
            idx, k = varying(group[0])
            d = len(idx)
            if len(group) != comb(d, k):
                raise AssertionError("Bad fiber cardinality")
            exact = normalize([prod(1 + theta*u*(2*y-1)
                                    for row, v in zip(table, mu) for y, u in zip(row, v))
                               for table in group])
            if independent(group, mu, theta) != exact:
                raise AssertionError("Conditional Bernoulli mismatch")
            raw = [sum(derivative(g, row) for g, row in zip(graphs, t)) for t in group]
            reference = [r - sum(raw)/len(raw) for r in raw]
            delta = [mu[0][j] - mu[1][j] for j in idx]
            score = [2*sum((row[j]-F(k, d))*v for j, v in zip(idx, delta)) for row, _ in group]
            info = (F(4*k*(d-k), d*(d-1))*sum((v - sum(delta)/d)**2 for v in delta)
                    if d >= 2 else F())
            if reference != score or info != F(sum(r*r for r in score), len(group)):
                raise AssertionError("Score or information mismatch")
            checks += 1
            informative += int(info > 0)
            tables += len(group)
    return {"fibers": checks, "tables": tables, "positive_information": informative}


def minimal():
    """Exact symbolic monomial ratios for two identical rows with sign-flipped states."""
    result = {}
    for n in range(5):
        groups = fibers(n, n)
        possible = 0
        for group in groups.values():
            signatures = set()
            for table in group:
                powers = Counter(table)
                powers.subtract(tuple(1-v for v in row) for row in table)
                signatures.add(tuple(sorted((x, k) for x, k in powers.items() if k)))
            possible += int(len(signatures) > 1)
        if (n < 4 and possible) or (n == 4 and possible == 0):
            raise AssertionError("Minimality failed")
        result[n] = {"fibers": len(groups), "nonconstant_for_generic_positive_row_weight": possible}
    return result


def four_positions():
    u = F(3, 4)
    graph = ((1, 1), ((u, 0), (u, 0), (0, u), (u, 0)))
    group = fibers(4, 4)[2, 3, (1, 1, 1, 2)]
    group.sort(key=lambda table: table[0].index(1))
    plus, minus = (law((graph, graph), group, x, F(1, 2)) for x in (1, -1))
    control = independent(group, [means(graph)]*2, F(1, 2))
    tv = sum(abs(p-q) for p, q in zip(plus, minus)) / 2
    if tv != F(1920, 143209) or control != (F(1, 3),)*3:
        raise AssertionError("Fourth position witness failed")
    # Analytic expression at other strengths. The leading nonzero term is cubic.
    for theta in (F(1, 100), F(1, 4), F(1, 2), F(3, 4), F(99, 100)):
        p, q = (law((graph, graph), group, x, theta) for x in (1, -1))
        w = theta*u / (1-u+3*u)
        if p[2]-q[2] != 32*w**3/((3-w*w)**2-36*w*w):
            raise AssertionError("Cubic expression mismatch")
    return {"plus": list(plus), "minus": list(minus), "matched_independent": list(control),
            "TV": tv, "conditional_equal_prior_accuracy": (1+tv)/2}


def positions(n, signs):
    return signs, tuple(tuple(F(19, 25) if i == j else F() for i in range(n)) for j in range(n))


def ticket_values(signs):
    n = len(signs)
    graphs = (positions(n, signs), positions(n, tuple(-s for s in signs)))
    out = {}
    for group in fibers(n, n).values():
        positive, negative = [law(graphs, group, x, F(13, 25)) for x in (1, -1)]
        for table, p, q in zip(group, positive, negative):
            out[table] = (len(group)*p, len(group)*(p+q)/2)
    return out


def optional_stopping():
    tickets = {table: value[0] for table, value in ticket_values((1, -1)).items()}
    if sum(tickets.values()) != len(tickets):
        raise AssertionError("Pair expectation must be one")
    # All 16 signs are equally likely. Stopping mid-pair, keep the old stake at 1.
    stopped = sum(1 if a == (0, 1) else v for (a, b), v in tickets.items()) / len(tickets)
    highest = max(tickets.values())
    if not stopped == 1+(highest-1)/16 > 1:
        raise AssertionError("Odd-time counterexample failed")
    return {"full_pair_mean": 1, "high": highest, "low": min(tickets.values()),
            "mid_pair_carry_forward_mean": stopped}


def copied_null():
    tickets = ticket_values((1, 1, -1, -1))
    # Each session samples two independent fair coins and expresses each twice.
    rows = [(u, u, v, v) for u, v in product((0, 1), repeat=2)]
    values = [tickets[a, b][1] for a in rows for b in rows]
    hot = max(values)
    if sorted(values) != [1]*14 + [hot]*2 or not hot**3 < 20 < hot**4:
        raise AssertionError("Unexpected support under the copy null")
    n = 32
    risk = sum(F(comb(n, i)*7**(n-i), 8**n) for i in range(4, n+1))
    return {"stake": "fixed half-half", "e_hot": hot, "single_pair_mean": sum(values)/16,
            "cross_after_hot_pairs": 4, "pairs": n, "ever_above_20": risk}


def log_bounds(ratio, terms=12):
    """Rational enclosure of log via dyadic rescaling and the atanh series."""
    if ratio < 1:
        lower, upper = log_bounds(1/ratio, terms)
        return -upper, -lower
    power = 0
    while ratio > 2:
        ratio /= 2
        power += 1
    def interval(x):
        z = (x-1)/(x+1)
        low = 2*sum(z**(2*i+1)/(2*i+1) for i in range(terms))
        return low, low + 2*z**(2*terms+1)/((2*terms+1)*(1-z*z))
    return tuple(a+power*b for a, b in zip(interval(ratio), interval(F(2))))


def hull():
    """Six-table conditional null. Check both ends of the null segment and each direction."""
    group = fibers(4, 4)[2, 2, (1, 1, 1, 1)]
    signs = (1, 1, -1, -1)
    graphs = (positions(4, signs), positions(4, tuple(-s for s in signs)))
    pos, neg = (law(graphs, group, x, F(13, 25)) for x in (1, -1))
    q = tuple((a+b)/2 for a, b in zip(pos, neg))
    uniform = (F(1, 6),)*6
    copy = tuple(F(int(row[0] == row[1]), 2) for row, _ in group)
    alpha = (6*max(q) - 1)/2
    if not (0 < alpha < 1 and sum(copy) == 1 and
            q == tuple((1-alpha)*u + alpha*c for u, c in zip(uniform, copy))):
        raise AssertionError("Mixture is not in the specified conditional null hull")
    bets = [tuple(a/b for a, b in zip(alt, q)) for alt in (pos, neg)]
    for bet, base in product(bets, [uniform, copy]):
        if sum(x*y for x, y in zip(bet, base)) != 1:
            raise AssertionError("Direction-specific statistic fails null equality")
    if any(a+b != 2 for a, b in zip(*bets)):
        raise AssertionError("Fresh direction mixture is not neutral")
    # A broader null: any mixture of the three uniform row-swap orbits.
    # It need not distribute its mass equally over the two middle orbits.
    orbits = []
    for i, (row, other) in enumerate(group):
        j = group.index((other, row))
        if i < j:
            orbits.append([i, j])
        if pos[i] != neg[j] or q[i] != q[j] or any(b[i]+b[j] != 2 for b in bets):
            raise AssertionError("Row-swap orbit mismatch")
    if len(orbits) != 3:
        raise AssertionError("Unexpected orbit count")
    # A predeclared TV tolerance between a null law and its image under T.
    bounds = {}
    for delta in (F(), F(1, 10), F(1, 2), F(1)):
        for bet in bets:
            hi = bet.index(max(bet))
            lo = group.index(group[hi][::-1])
            envelope = 1 + delta*max(abs(t-1) for t in bet)
            if ((1+delta)*bet[hi]+(1-delta)*bet[lo])/2 != envelope:
                raise AssertionError("TV envelope is not attained")
            if delta == 1 and max(bet) != envelope:
                raise AssertionError("Unconstrained null must forbid evidence growth")
            bounds[str(delta)] = envelope
    # Rigorous, outward rounded bounds in billionths of a nat.
    scale = 10**9
    logs = [log_bounds(x) for x in bets[0]]
    lo, hi = [scale*sum(p*bound[k] for p, bound in zip(pos, logs)) for k in range(2)]
    bracket = [lo//1, -(-hi//1)]
    if not 599050000 < bracket[0] <= bracket[1] < 599150000:
        raise AssertionError("Conditional log growth rounding mismatch")
    # For three such pairs, the persistent prior mixture is a likelihood ratio
    # against Q^3. The likelihood ratio is exactly the mixture of products.
    for indices in product(range(6), repeat=3):
        ratio = sum(prod(alt[j] for j in indices) for alt in (pos, neg))/(2*prod(q[j] for j in indices))
        if ratio != sum(prod(bet[j] for j in indices) for bet in bets)/2:
            raise AssertionError("Persistent-direction likelihood ratio mismatch")
    return {"alpha": alpha, "uniform": uniform, "copy": copy, "A_plus": pos, "A_minus": neg,
            "Q": q, "directional_e_plus": bets[0], "directional_e_minus": bets[1],
            "row_swap_orbits": orbits, "KL_bounds_in_billionths_of_nat": bracket,
            "TV_envelopes": bounds,
            "three_pair_paths_checked": 6**3}


def protected():
    """Conditionally valid for the convex hull of two specified null laws.

    In each fiber use a direction-specific score divided by the larger
    of its two null expectations. Mix whole directional processes, so a
    direction must recur across pairs. This is not valid for arbitrary copies.
    """
    tickets = ticket_values((1, 1, -1, -1))
    copies = [(u, u, v, v) for u, v in product((0, 1), repeat=2)]
    possible = set(product(copies, repeat=2))
    out = {}
    for group in fibers(4, 4).values():
        subset = [key for key in group if key in possible]
        null_groups = [group] + ([subset] if subset else [])
        for orientation in (0, 1):
            score = {k: tickets[k][0] if orientation == 0 else 2*tickets[k][1] - tickets[k][0]
                     for k in group}
            def expectation(g):
                return sum(score[k] for k in g) / len(g)
            upper = max(expectation(g) for g in null_groups)
            for k in group:
                out.setdefault(k, []).append(score[k] / upper)
            if any(sum(out[k][orientation] for k in g) > len(g) for g in null_groups):
                raise AssertionError("Conditional null mean above one")

    # Exact recursion over 32 pairs. Directional products depend only on
    # counts of the two extreme patterns; losing paths can recover later.
    plus = ((1, 1, 0, 0), (0, 0, 1, 1))
    high, low = out[plus]
    if sorted(map(tuple, (out[k] for k in possible))) != sorted([(F(1), F(1))]*14 +
                                                                [(high, low), (low, high)]):
        raise AssertionError("Unexpected protected copy support")
    def mix(i, j, a=high, b=low):
        return (a**i * b**j + b**i * a**j) / 2
    def risk(p, q, a, b, n=32):
        alive, crossed = {(0, 0): F(1)}, F()
        for _ in range(n):
            new = Counter()
            for (i, j), mass in alive.items():
                for x, y, chance in ((i, j, 1-p-q), (i+1, j, p), (i, j+1, q)):
                    if not chance:
                        continue
                    if mix(x, y, a, b) >= 20:
                        crossed += mass * chance
                    else:
                        new[x, y] += mass * chance
            alive = new
        if crossed + sum(alive.values()) != 1:
            raise AssertionError("Lost probability mass")
        return crossed
    raw_high, raw_half = tickets[plus]
    raw_low = 2*raw_half - raw_high
    optimal = hull()["directional_e_plus"]
    if not (max(optimal) == high and min(optimal) == low and optimal.count(1) == 4):
        raise AssertionError("The two protections disagree on the extreme orientations")
    panel = {}
    scale = 1 + (high-1)/10
    for rule, a, b in [("raw_repeated_half", raw_half, raw_half),
                       ("protected_repeated_half", F(1), F(1)),
                       ("raw_mixture_of_products", raw_high, raw_low),
                       ("protected_mixture_TV_0.1", high/scale, low/scale),
                       ("protected_mixture_of_products", high, low)]:
        panel[rule] = {"copy_null": risk(F(1, 16), F(1, 16), a, b),
                       "one_sided_example": risk(F(1, 8), F(0), a, b)}
    if not (high + low == 2 and panel["protected_mixture_of_products"]["copy_null"] <= F(1, 20)
            and panel["raw_repeated_half"]["copy_null"] == copied_null()["ever_above_20"]):
        raise AssertionError("Safety check failed")
    return {"null_family": "uniform fiber or known adjacent copies, or any conditional mixture",
            "e_high_if_orientation_known": high, "e_low_if_orientation_known": low,
            "fixed_half_each_step_hot": (high + low) / 2,
            "six_identical_hot_pairs_mixture_of_products": mix(6, 0),
            "three_each_mixture_of_products": mix(3, 3),
            "cross_32": panel}


def exact():
    return {"scope": "Hand-constructed, exact conditional calculations only",
            "smallest": minimal(), "four": four_positions(),
            "algebra": check_score_and_normalizer(), "stopping": optional_stopping(),
            "duplicates": copied_null(), "protected": protected(),
            "factorization": factorization(), "time_clock": time_clock(), "hull": hull()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    report = json.dumps(exact(), sort_keys=True, indent=2, default=str)
    if args.check:
        if json.loads(args.check.read_bytes()) != json.loads(report):
            raise SystemExit("Mismatch in exact calculation")
        print("Verified exact fractions and finite-table identities")
    else:
        print(report)


if __name__ == "__main__":
    main()
