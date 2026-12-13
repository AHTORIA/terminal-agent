"""R21 independent controls. Pure prefix forecasting from R19 visible tuples.

No hidden labels, language models, imported predictors or attribution likelihoods.
A positive score favors action 1. Scores are signed margins, not probabilities.
"""
from collections import Counter
from math import exp, fsum, inf

HALVES = (2, 8, 32)
STEPS = (.125, .25, .5, 1.)
SIZE = 2 + 8  # two action slopes, at most eight ordinal effects
EPS = 1e-11
HALF_SILENT = 16


def _clip(x):
    return max(-1., min(1., x))


def _margin(x):
    return 0. if abs(x) < EPS else _clip(x)


def _rows(moves, cues, *, cap=True):
    """Return rows (weight, context-0 feature, context-1 feature, response).

    A repeated candidate/hint bucket shares one unit before source clipping.
    Credits depend only on visible links, not the approval signs.
    """
    if len(moves) > 5 or len(cues) > 8:
        raise ValueError("At most five moves and eight cues per session")
    if any(type(v) is not int or v not in (0, 1) for pair in moves for v in pair):
        raise ValueError("Binary contexts and actions required")
    if any(len(pair) != 2 for pair in moves):
        raise ValueError("A move is (context, action)")
    linked = []
    for yes, eligible, hint in cues:
        eligible = tuple(eligible)
        if not eligible:
            continue  # same exclusion as R19 before any cue metadata is used
        if (type(yes) is not bool or
                any(type(i) is not int or not 0 <= i < len(moves) for i in eligible) or
                eligible != tuple(sorted(set(eligible))) or
                hint is not None and (type(hint) is not int or hint not in eligible)):
            raise ValueError("Invalid cue")
        linked.append((1. if yes else -1., eligible, hint))
    sizes = Counter((c, h) for _, c, h in linked)
    loads = [0.] * len(moves)
    parts = []
    for y, candidates, hint in linked:
        # Same soft recency and hint ratios as the R19 observable interface.
        ratios = [(6. if i == hint else 1.) * .78**(candidates[-1]-i) for i in candidates]
        total = fsum(ratios) * (sizes[candidates, hint] if cap else 1)
        credits = [(i, r/total) for i, r in zip(candidates, ratios)]
        for i, w in credits:
            loads[i] += w
        parts.append((y, credits))
    rows = []
    for y, credits in parts:
        x = [0., 0.]
        mass = 0.
        for i, w in credits:
            c, a = moves[i]
            weight = w / max(1., loads[i]) if cap else w
            mass += weight
            x[c] += weight * (2*a-1)
        rows.append((mass, x[0]/mass, x[1]/mass, y))
    return rows


def _compact(rows, cues):
    """Use one ordinal effect per visible signature, in first-appearance order.

    Rows in a signature have identical action features. Replacing their signs
    by the weighted mean subtracts a model-independent within-group variance.
    """
    keys = [(tuple(eligible), hint) for _, eligible, hint in cues if eligible]
    groups = {}
    for key, (mass, a, b, y) in zip(keys, rows, strict=True):
        row = groups.setdefault(key, [0., a, b, 0.])
        row[0] += mass
        row[3] += mass*y
    return [(w, a, b, y/w) for w, a, b, y in groups.values()]


def _terms(rows, kind):
    """Upper normal equations after eliminating this session's intercept."""
    penalty = {"soft": 1., "raw": inf, "within": 0.}[kind]
    matrix = [[0.] * (SIZE+1) for _ in range(SIZE)]
    sums = [0.] * (SIZE+1)
    total = 0.
    for j, (w, x0, x1, y) in enumerate(rows):
        features = [(0, x0), (1, x1)]
        if kind != "raw" and not (kind == "within" and j == 0):
            features.append((2+j, 1.))
        features.append((SIZE, y))
        total += w
        for index, (i, f) in enumerate(features):
            sums[i] += w*f
            if i != SIZE:
                for k, g in features[index:]:
                    matrix[i][k] += w*f*g
    if total and penalty != inf:
        for i, x in enumerate(sums[:-1]):
            if x:
                for k in range(i, SIZE+1):
                    matrix[i][k] -= x*sums[k]/(penalty+total)
    return matrix


def _solve(matrix, kind):
    """Small symmetric positive-definite solve. The two slopes share a penalty."""
    # Ordinal positions form prefixes. With a free day intercept (within)
    # the first position is the reference. Drop numerically empty columns.
    columns = [j for j in range(2, SIZE) if matrix[j][j] > 1e-14] + [0, 1]
    n = len(columns)
    a = [[matrix[min(i, j)][max(i, j)] for j in columns] + [matrix[i][-1]]
         for i in columns]
    # ||beta||^2 + (beta_0 - beta_1)^2 + 2||position||^2 in soft mode.
    for i in range(n-2):
        if kind == "soft":
            a[i][i] += 2.
    a[n-2][n-2] += 2.
    a[n-2][n-1] -= 1.
    a[n-1][n-1] += 2.
    for i, row in enumerate(a):
        if row[i] <= 0.:
            raise ArithmeticError("Degenerate normal equations")
        for j in range(i+1, n):
            scale = row[j]/row[i]
            for k in range(j, n+1):
                a[j][k] -= scale*row[k]
    coeff = [0.] * SIZE
    for i in range(n-1, -1, -1):
        row = a[i]
        rest = fsum(row[j]*coeff[columns[j]] for j in range(i+1, n))
        coeff[columns[i]] = (row[-1]-rest)/row[i]
    return tuple(coeff)


class _Weights:
    """Exponential weights on past bounded proxy losses, with optional decay."""
    def __init__(self, count, rate, decay=1.):
        self.rate = rate
        self.decay = decay
        self.logits = [0.] * count

    def weights(self):
        odds = [exp(x) for x in self.logits]
        total = fsum(odds)
        return [x/total for x in odds]

    def observe(self, losses):
        scores = [v-self.rate*loss for v, loss in zip(self.logits, losses)]
        peak = max(scores)
        self.logits = [self.decay*(v-peak) for v in scores]


def _loss(coef, rows):
    """Prequential squared loss on observed reactions after the choice was fixed."""
    total = fsum(r[0] for r in rows)
    if not total:
        return 0.
    return fsum(w*(_clip(c0*coef[0]+c1*coef[1]+coef[2+j])-y)**2
                for j, (w, c0, c1, y) in enumerate(rows))/(4*total)


def _combine(values, weights):
    return tuple(fsum(w*v[c] for w, v in zip(weights, values)) for c in (0, 1))


class _Ridge:
    """Discounted weighted least squares with session and ordinal nuisance effects."""
    def __init__(self, kind="soft", halves=HALVES):
        self.kind = kind
        self.discounts = tuple(2**(-1/h) for h in halves)
        self.coeffs = [(0.,)*SIZE] * len(halves)
        self.stats = [_terms((), kind) for _ in halves]
        self.meta = _Weights(len(halves), 4., 2**(-1/16))

    def margins(self):
        return [(_clip(b[0]), _clip(b[1])) for b in self.coeffs]

    def forecast(self):
        return _combine(self.margins(), self.meta.weights())

    def observe(self, rows):
        self.meta.observe([_loss(b, rows) for b in self.coeffs])
        terms = _terms(rows, self.kind)
        for h, (matrix, decay) in enumerate(zip(self.stats, self.discounts)):
            for i, row in enumerate(matrix):
                for j in range(i, SIZE+1):
                    row[j] = decay*row[j]+terms[i][j]
            self.coeffs[h] = _solve(matrix, self.kind)


class _Project:
    """Online projected linear reward maximization, independently per context."""
    def __init__(self):
        self.states = [[0.]*len(STEPS) for _ in range(2)]
        self.meta = [_Weights(len(STEPS), .5) for _ in range(2)]

    def forecast(self):
        return tuple(fsum(v*w for v, w in zip(state, meta.weights()))
                     for state, meta in zip(self.states, self.meta))

    def observe(self, rows):
        for c, meta in enumerate(self.meta):
            g = _clip(fsum(r[0]*r[c+1]*r[-1] for r in rows))
            old = self.states[c]
            meta.observe([-s*g for s in old])
            self.states[c] = [_clip(s+rate*g) for s, rate in zip(old, STEPS)]


class _Panel:
    def __init__(self):
        self.main = _Ridge()
        self.ordered = _Ridge()
        self.raw = _Ridge("raw")
        self.within = _Ridge("within", (8,))
        self.uncapped = _Ridge()
        self.project = _Project()

    def scores(self):
        margins = self.main.margins()
        scores = {
            "r21x_ridge": self.main.forecast(),
            "r21x_ordered": self.ordered.forecast(),
            "r21x_project": self.project.forecast(),
            "r21x_ogd": tuple(v[STEPS.index(.5)] for v in self.project.states),
            "r21x_fixed": _combine(margins, (1/len(margins),)*len(margins)),
            "r21x_fast": margins[0], "r21x_slow": margins[-1],
            "r21x_raw": self.raw.forecast(),
            "r21x_within": self.within.forecast(),
            "r21x_uncapped": self.uncapped.forecast(),
        }
        return {name: tuple(map(_margin, pair)) for name, pair in scores.items()}

    def observe(self, moves, cues):
        rows = _rows(moves, cues)
        self.main.observe(_compact(rows, cues))
        for model in (self.ordered, self.raw, self.within, self.project):
            model.observe(rows)
        self.uncapped.observe(_compact(_rows(moves, cues, cap=False), cues))
        return bool(rows)


def measure(observed):
    """Predict both contexts before requesting the next visible session."""
    panel = _Panel()
    scores = panel.scores()
    choices = {k: [] for k in scores}
    confidence = {k: [] for k in scores}
    iterator = iter(observed)
    while True:
        previous = {k: decisions[-1] if decisions else (0, 0) for k, decisions in choices.items()}
        actions = {k: tuple(old if x == 0. else int(x > 0.) for x, old in zip(s, previous[k]))
                   for k, s in scores.items()}
        try:
            day = next(iterator)
        except StopIteration:
            return choices, confidence
        for k in scores:
            choices[k].append(actions[k])
            confidence[k].append(scores[k])
        active = panel.observe(*day)
        updated = panel.scores()
        if not active:
            # A slow estimator can overtake an opposite, faster one while
            # nothing is observed. Keep clock decay in the internal fit,
            # but never let this alone flip the published direction.
            for k, old in scores.items():
                if k not in ("r21x_project", "r21x_ogd"):
                    updated[k] = tuple(_margin(v*2**(-1/HALF_SILENT)) for v in old)
        scores = updated


def predict(observed):
    return measure(observed)[0]
