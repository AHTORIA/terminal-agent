"""R31 independent comparators. Sole input is the current observation.

No data loaders, reference outcomes, report hints or shared state.
"""
from __future__ import annotations

import numpy as np


def _kernels(age, drift, horizon):
    """Design-only candidate tapers and their worst-case drift and variance proxies."""
    if not age.size:
        return np.zeros((1, 0), int), np.zeros(1), np.zeros(1)
    candidates = np.ones((1, age.size), int)
    if drift:
        width = np.geomspace(2, 4 * horizon, 64)
        taper = np.maximum(0, np.rint(4 * (1 - age[None, :] / width[:, None]))).astype(int)
        candidates = np.vstack([candidates, taper[taper.sum(1) > 0]])
    unit = candidates / candidates.sum(axis=1, keepdims=True)
    return candidates, drift * (unit @ age), 0.25 * np.sum(unit**2, axis=1)


def _pick_weights(ages, drift, horizon):
    w0, b0, v0 = _kernels(ages[0], drift, horizon)
    w1, b1, v1 = _kernels(ages[1], drift, horizon)
    proxy = b0[:, None] + b1 + 1.645 * np.sqrt(v0[:, None] + v1)
    i, j = np.unravel_index(np.argmin(proxy), proxy.shape)
    return w0[i], w1[j]


def _law(upper, slack, weights):
    """Each row is the distribution of an integer-weighted independent Bernoulli sum."""
    result = np.zeros((len(upper), 1 + int(weights.sum())))
    result[:, 0] = 1
    used = 0
    for bias, w in zip(slack, weights):
        if w:
            p = np.clip(upper + bias, 0, 1)[:, None]
            shifted = result[:, :used+1] * p
            result[:, :used+1] *= 1 - p
            result[:, w:w+used+1] += shifted
            used += w
    return result


def _tail(z, obs_sum, weights, slack, cells=128):
    """Bound P(stat >= obs_sum) over every nuisance value and admissible path under delta <= z.

    Arm 0 counts failures, arm 1 successes. Both random counts are increasing in
    the test statistic. For each nuisance cell independently take the larger
    favorable-outcome probability in each arm, even at opposite endpoints.
    """
    w0, w1 = weights
    scale0 = max(int(w0.sum()), 1)
    scale1 = max(int(w1.sum()), 1)
    cuts = np.linspace(max(0., -z), min(1., 1-z), cells+1)
    f0 = _law(1 - cuts[:-1], slack[0], w0)
    f1 = _law(z + cuts[1:], slack[1], w1)
    # Integer ceil division, including the inclusive tail and unattainable counts.
    threshold = (obs_sum - scale0 * np.arange(f1.shape[1]) + scale1 - 1) // scale1
    survival = np.zeros((cells, f0.shape[1]+1))
    survival[:, :-1] = f0[:, ::-1].cumsum(axis=1)[:, ::-1]
    cols = np.clip(threshold, 0, f0.shape[1])
    return float((survival[:, cols] * f1).sum(axis=1).max())


def _lower(obs_sum, weights, slack):
    if obs_sum == 0:
        return -1.
    lo, hi = -1., 1.
    # Return the rejected side only. A missed rejection costs precision, not coverage.
    for _ in range(14):
        z = (lo + hi) / 2
        if _tail(z, obs_sum, weights, slack) < .05 - 1e-10:
            lo = z
        else:
            hi = z
    return lo


def vexact(obs):
    """Single-person conditional frequentist interval, using the verified subset alone."""
    T = int(obs["query"])
    v = float(obs["drift"])
    data = [[], []]
    for row in obs["days"]:
        if row["verified"] is not None:
            data[row["action"]].append((T-row["day"], row["verified"]))
    age = [np.array([t for t, _ in items]) for items in data]
    y = [np.array([outcome for _, outcome in items], int) for items in data]
    w = _pick_weights(age, v, T)
    scales = [max(int(x.sum()), 1) for x in w]
    slack = [v * x for x in age]
    a = int(w[0] @ (1-y[0])) * scales[1] + int(w[1] @ y[1]) * scales[0]
    maximum = int(w[0].sum()) * scales[1] + int(w[1].sum()) * scales[0]
    lo = _lower(a, w, slack)
    hi = -_lower(maximum - a, w, slack)
    # Mild regularization of the weighted mean, separate from interval inversion.
    rates = []
    for weights, outcomes in zip(w, y):
        if weights.sum():
            ess = float(weights.sum()**2 / (weights @ weights))
            rates.append((.5 + ess * np.average(outcomes, weights=weights)) / (1 + ess))
        else:
            rates.append(.5)
    return dict(lo=lo, hi=hi, estimate=float(rates[1] - rates[0]),
                meta=dict(verified=[len(arm) for arm in data], used=[int(np.count_nonzero(x)) for x in w]))


def _quadrature(low, high, order):
    if low == high:
        return np.array([float(low)]), np.zeros(1)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return low + (high-low) * (1 + nodes) / 2, np.log(weights / 2)


def _grid(obs, n_mu, n_rate, n_slope, shape):
    """Independent per-arm priors on the endpoint, logit slope and two reporting rates."""
    rate, mass = _quadrature(obs["r_min"], obs["r_max"], n_rate)
    if obs["drift"]:
        slope, prob = _quadrature(-1., 1., n_slope)
    else:
        slope, prob = np.zeros(1), np.zeros(1)
    mu = (np.arange(n_mu) + .5) / n_mu
    logu = (shape - 1.) * np.log(mu * (1 - mu))
    prior = (logu[:, None, None, None] + prob[None, :, None, None]
             + mass[None, None, :, None] + mass[None, None, None, :])
    u, d, r0, r1 = (x.ravel() for x in np.meshgrid(mu, slope, rate, rate, indexing="ij"))
    return np.log(u / (1-u)), d * (4 * obs["drift"]), r0, r1, prior.ravel()


def _evidence(obs, grid, bins):
    """Likelihood for an empty matching plus log increments for each allowed edge.

    A verified sign contributes its outcome likelihood exactly once. Conditional
    on that sign, the passive report only changes its retention likelihood.
    """
    T, D = obs["query"], obs["max_delay"]
    logit, slope, r0, r1, prior = grid
    # A small contamination floor permits off-model absences even at a rate of one.
    r0, r1 = (np.clip(r, 1e-8, 1-1e-8) for r in (r0, r1))
    rate = [r0, r1]
    laws = []
    features = {}
    for action in range(2):
        base = prior.copy()
        groups = {}
        for row in obs["days"]:
            if row["action"] != action:
                continue
            age = T-row["day"]
            # Midpoint compression affects the trajectory only. The censoring
            # window always uses the true age of the source day.
            center = (int((age-1)*bins/T)+.5)*T/bins + .5 if obs["drift"] else 0
            reached = min(age, D) / D
            groups.setdefault((center, reached, row["verified"]), []).append(row["day"])
        odds = []
        for (center, reached, y), days in groups.items():
            u = 1 / (1 + np.exp(np.clip(center * slope-logit, -500, 500)))
            pi = [1-u, u]
            if y is None:
                no = 1 - reached * (pi[0]*r0 + pi[1]*r1)
                base += len(days) * np.log(no)
                signs = (0, 1)
            else:
                no = 1 - reached * rate[y]
                base += len(days) * np.log(np.maximum(pi[y], 1e-300) * no)
                signs = (y,)
            for sign in signs:
                # Under a uniform delay, the factor 1/D is common to all
                # source assignments for each observed report and cancels.
                likelihood = rate[sign] * (pi[sign] if y is None else 1.)
                for day in days:
                    features[day, sign] = action, len(odds)
                odds.append(np.log(np.maximum(likelihood, 1e-300)) - np.log(no))
        laws.append((base, np.asarray(odds).reshape(-1, len(base))))
    offset = laws[0][1].shape[0]
    features = {edge: idx + offset*a for edge, (a, idx) in features.items()}
    return laws, features


def _plan(obs, features):
    """Finite-state matching on the sliding source window, ignoring uncalibrated hints.

    The state is a bit set of already used sources needed in a future report.
    Each transition chooses one source of the next report. Each distinct path
    is one injective assignment, with no post-hoc greedy tie breaking.
    """
    events = sorted(obs["reports"], key=lambda r: (r["day"], r["sources"], r["y"]))
    choices = [[(1 << i, features[i, r["y"]]) for i in r["sources"] if (i, r["y"]) in features]
               for r in events]
    future, needed = [], 0
    for group in reversed(choices):
        future.append(needed)
        needed |= sum(bit for bit, _ in group)
    states = [0]
    result = []
    for possible, keep in zip(choices, reversed(future)):
        incoming = {}
        for prev, state in enumerate(states):
            for bit, feature in possible:
                if not state & bit:
                    incoming.setdefault((state | bit) & keep, []).append((prev, feature))
        if not incoming:
            raise ValueError("No compatible linkage")
        states = list(incoming)
        width = max(map(len, incoming.values()))
        # Pad with zero mass edges. A negative feature indexes the terminal zero.
        data = np.array([v + [(0, -1)] * (width-len(v)) for v in incoming.values()], int)
        result.append((data[:, :, 0], data[:, :, 1]))
    return result


def _assign(plan, odds, uniforms):
    """Forward filtering then exact backward draws, conditional on each chain's grid point."""
    chains, n_features = odds.shape
    padded = np.column_stack((odds, np.zeros(chains)))
    forward = np.ones((chains, 1))
    transitions = []
    for source, edge in plan:
        mass = forward[:, source] * padded[:, edge]
        if edge.shape[1] > 1:
            prefix = mass.cumsum(axis=2)
            forward = prefix[:, :, -1]
            transitions.append((source, edge, prefix))
        else:
            forward = mass[:, :, 0]
            transitions.append((source, edge, None))
        # Keep the unscaled prefix for conditional draws.
        forward = forward / forward.sum(axis=1, keepdims=True)
    assigned = np.zeros((chains, n_features))
    state = np.zeros(chains, int)
    ids = np.arange(chains)
    for (source, edge, prefix), coin in zip(reversed(transitions), uniforms):
        if prefix is None:
            index = 0
        else:
            cdf = prefix[ids, state]
            index = (cdf < coin[:, None] * cdf[:, -1:]).sum(axis=1)
        assigned[ids, edge[state, index]] += 1
        state = source[state, index]
    return assigned


def _posterior(obs, *, n_mu=41, n_rate=7, n_slope=5, bins=10, shape=1.,
               chains=24, warmup=4, kept=5, seed=73129):
    """Data augmentation on two arm-specific grids, Rao-Blackwellizing the endpoint."""
    grid = _grid(obs, n_mu, n_rate, n_slope, shape)
    laws, features = _evidence(obs, grid, bins)
    plan = _plan(obs, features)
    rng = np.random.default_rng(seed)
    starting = [rng.integers(len(base), size=chains) for base, _ in laws]
    post = np.zeros((n_mu, n_mu))
    for sweep in range(warmup + kept):
        odds = np.exp(np.concatenate([log_odds[:, point].T for (_, log_odds), point in zip(laws, starting)], axis=1))
        assignments = _assign(plan, odds, rng.random((len(plan), chains)))
        conditional = []
        begin = 0
        for a, (base, log_odds) in enumerate(laws):
            end = begin + len(log_odds)
            logp = base + assignments[:, begin:end] @ log_odds
            p = np.exp(logp - logp.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            conditional.append(p.reshape(chains, n_mu, -1).sum(axis=2))
            cdf = p.cumsum(axis=1)
            cdf[:, -1] = 1
            starting[a] = (cdf < rng.random((chains, 1))).sum(axis=1)
            begin = end
        if sweep >= warmup:
            post += conditional[0].T @ conditional[1]
    # Diagonal sums give the marginal mass of u1 - u0.
    diff = np.arange(n_mu)[None, :] - np.arange(n_mu)[:, None]
    mass = np.bincount((diff+n_mu-1).ravel(), weights=post.ravel())
    return mass / mass.sum()


def _summarize(mass, inflation=1.):
    """Central 90% probability interval under the working model, optionally expanded."""
    size = (len(mass)+1) // 2
    grid = np.arange(1-size, size)/size
    estimate = float(grid @ mass)
    edges = (np.arange(2*size) + .5 - size)/size
    lo, hi = np.interp([.05, .95], np.r_[0., mass.cumsum()], edges)
    return dict(lo=float(np.clip(estimate + inflation*(lo-estimate), -1, 1)),
                hi=float(np.clip(estimate + inflation*(hi-estimate), -1, 1)), estimate=estimate)


def linkbayes(obs):
    """Working-model comparator with one development-selected widening factor."""
    return _summarize(_posterior(obs, shape=8.), inflation=1.625)


METHODS = {"vexact": vexact, "linkbayes": linkbayes}
