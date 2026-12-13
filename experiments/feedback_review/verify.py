"""R16/R17 independent review. Hand-built blocks only, no dataset or generator imports."""
import ast
from collections import Counter
from hashlib import sha256
from itertools import product
from math import comb, fsum, isclose, log
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CORE = ROOT / "examples/emotional-companion/core"
ORIGINAL = "a774d724d0d190aa67445eb956600fd01a948058"
REPAIRED = "d0295f81bf7f831f9427933172be9bde764e9937"
REV = ORIGINAL if "--original" in sys.argv else REPAIRED if "--repaired" in sys.argv else None


def read(path):
    if REV:
        name = path.relative_to(ROOT).as_posix()
        return subprocess.check_output(["git", "show", f"{REV}:{name}"], cwd=ROOT)
    return path.read_bytes()


# Do not initialize any application code. Only the two named files are import targets.
namespace = sys.modules["_r16review"] = ModuleType("_r16review")
namespace.__path__ = []
for module_name in ("credit", "relative"):
    source = CORE / f"{module_name}.py"
    module = ModuleType("_r16review." + module_name)
    module.__package__ = "_r16review"
    module.__file__ = str(source)
    sys.modules[module.__name__] = module
    exec(compile(read(source), str(source), "exec"), module.__dict__)
from _r16review.credit import Model, Link, Cue, Block, Filter, TOL
from _r16review.relative import RelativeFilter, condition


def functions(relpath, names, env):
    """Execute only requested pure definitions. Skip module-level imports and main."""
    path = ROOT / "experiments" / relpath
    nodes = ast.parse(read(path).decode("utf-8")).body
    subset = [n for n in nodes if (
        isinstance(n, ast.FunctionDef) and n.name in names or
        isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in names)]
    if len(subset) != len(names):
        raise ValueError(f"Unexpected definitions in {relpath}")
    exec(compile(ast.Module(body=subset, type_ignores=[]), str(path), "exec"), env)


selected = dict(Model=Model, Link=Link, Cue=Cue, Block=Block, Filter=Filter, TOL=TOL,
                RelativeFilter=RelativeFilter, np=np, Counter=Counter)
functions("feedback/players.py", ["THRESHOLDS", "evidence", "mode", "margins", "switch", "bayes"], selected)
functions("feedback/evaluate.py", ["RATIOS", "eligible", "counts", "contrast"], selected)
functions("relative/predict.py", ["relative", "centered"], selected)
api = SimpleNamespace(**selected)


def hashes():
    files = [CORE / "credit.py", CORE / "relative.py"]
    files += [ROOT / "experiments" / rel for rel in ("feedback/players.py",
              "feedback/evaluate.py", "relative/predict.py")]
    return {p.relative_to(ROOT).as_posix(): sha256(read(p).replace(b"\r\n", b"\n")).hexdigest()
            for p in files}


def hand(moves, links, signs):
    """Paper parameters. Independently construct edges to check the visible adapter."""
    rows = []
    for (eligible, hint), yes in zip(links, signs, strict=True):
        w = [(6 if i == hint else 1) * .78 ** (eligible[-1] - i) for i in eligible]
        edges = []
        for i, weight in zip(eligible, w):
            factors = tuple(1 + .52 * (1 if (a == moves[i][1]) == yes else -1) for a in (0, 1))
            edges.append(Link(i, .76 * weight / fsum(w), factors, factors[::-1]))
        rows.append(Cue(.24 if eligible else 1., tuple(edges)))
    return Block(tuple(c for c, _ in moves), tuple(rows))


def observed(moves, links, signs):
    return moves, tuple((y, eligible, hint) for (eligible, hint), y in zip(links, signs, strict=True))


CONFIGS = [
    ((), ()),
    (((0, 0),), (((0,), None), ((), None))),
    (((0, 0), (0, 0)), (((0,), None), ((0,), None), ((0, 1), None))),
    (((0, 0), (1, 1), (0, 1)), (((0,), None), ((0, 1), None),
                                  ((0, 1, 2), 0), ((1, 2), 2))),
]


def brute(block, profile, exclusive, replacement=None):
    """Explicit cartesian product over all partial assignments, no subset DP."""
    if replacement == (-1, -1):
        return 1.
    rows = []
    for pos, cue in enumerate(block.cues):
        forced = replacement is not None and replacement[0] == pos
        row = [(None, 1. if forced else cue.outside)]
        for edge in cue.links:
            option = profile[block.contexts[edge.source]]
            if forced:
                row += [(edge.source, reading[option]) for reading in (edge.factors, edge.reversed_factors)]
            else:
                row.append((edge.source, edge.weight * edge.factors[option]))
        rows.append([row[replacement[1]]] if forced else row)
    accepted = []
    for assignment in product(*rows):
        used = [i for i, _ in assignment if i is not None]
        if exclusive and len(used) != len(set(used)):
            continue
        weight = 1.
        for _, factor in assignment:
            weight *= factor
        accepted.append(weight)
    return fsum(accepted)


def dense_transition(model):
    matrix = np.zeros((len(model.profiles),) * 2)
    for first, last, h, _ in model.groups:
        matrix[first:last, first:last] = h / (last - first)
        matrix[first:last, first:last] += (1 - h) * np.eye(last - first)
    return matrix


def enumerate_laws():
    errors, arrays, distributions = Counter(), 0, 0
    for exclusive in (True, False):
        m = Model(exclusive=exclusive, repairs=True)
        for moves, links in CONFIGS:
            signs = list(product((False, True), repeat=len(links)))
            r = np.array([sum(y) for y in signs])
            blocks = [hand(moves, links, y) for y in signs]
            z = np.array([[brute(block, x, exclusive) for x in m.profiles] for block in blocks])
            e = [condition(m, block, y) for block, y in zip(blocks, signs)]
            arrays += len(signs)
            def check(key, a, b):
                diff = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
                if not diff < 5e-12:
                    raise AssertionError((key, diff))
                errors[key] = max(errors[key], diff)
            check("joint_Z", [m.compile(block).value for block in blocks], z)
            c = np.array([z[r == num].sum(axis=0) for num in r])
            check("given_count", [obs.given_count for obs in e], z / c)
            check("count_mass", [obs.count_mass for obs in e], c / z.sum(axis=0))
            # Fixed, asymmetric prior makes equal-weights-only errors visible.
            prior = np.arange(1., len(m.profiles) + 1)
            prior /= prior.sum()
            for num in np.unique(r):
                tickets = [comb(obs.n, obs.r) * np.dot(obs.given_count, prior)
                           for obs in e if obs.r == num]
                check("mean_e_under_uniform_arrangement", np.mean(tickets), 1.)
            for rate in (0., .23, .5, 1.):
                law = np.array([x.emission(rate) for x in e])
                check("normalization", law.sum(axis=0), 1.)
                check("emission", law, (1-rate)*z/z.sum(axis=0) + rate*z/c/(len(links)+1))
                distributions += law.shape[1]
    return {"sign_arrays": arrays, "state_rate_laws": distributions, "max_errors": dict(errors)}


def replay_edits():
    blocks = [hand(*CONFIGS[j], s) for j, s in [(3, (True, False, False, True)),
              (1, (True, False)), (0, ()), (2, (False, True, True)), (3, (False, False, True, True))]]
    n, worst = 0, 0.
    for exclusive in (True, False):
        m = Model(exclusive=exclusive, repairs=True)
        f = Filter(m)
        for block in blocks:
            f.add(block)
        transition = dense_transition(m)
        cases = [(-1, -2, -2)]
        for b, block in enumerate(blocks):
            if block.cues:
                cases.append((b, -1, -1))
            for j, cue in enumerate(block.cues):
                cases += [(b, j, v) for v in range(1 + 2 * len(cue.links))]
        for context in (0, 1):
            lookup = {(a.block, a.cue, a.variant): a.probabilities for a in f.alternatives(context, "repair")}
            lookup[-1, -2, -2] = f.forecast(context)
            if set(lookup) != set(cases):
                raise AssertionError("Different alternatives")
            for b, j, v in cases:
                state = np.array(m.prior)
                for idx, block in enumerate(blocks):
                    state *= [brute(block, p, exclusive, (j, v) if idx == b else None) for p in m.profiles]
                    state = state @ transition
                prob = np.array([sum(q for q, p in zip(state, m.profiles) if p[context] == action)
                                 for action in (0, 1)]) / state.sum()
                worst = max(worst, float(np.max(abs(prob - lookup[b, j, v]))))
                n += 1
    if worst > 5e-12:
        raise AssertionError(worst)
    return {"contrasts": n, "max_probability_error": worst}


def causal_prefix():
    rows = [observed(*CONFIGS[idx], signs) for idx, signs in (
        (3, (True, False, True, True)), (0, ()), (2, (False, True, True)), (1, (True, False)),
        (3, (False, False, False, True)), (2, (False, True, False)), (0, ()))]
    arm = SimpleNamespace(code="joint", hazards=(.02, .2), shared=.5, exclusive=True,
                          guard="repair", assign="soft", accuracy=.76, outside=.24)

    def core_decisions(hist):
        return {**api.bayes(hist, arm, thresholds=(34,)), **api.relative(hist)[0],
                "centered": api.centered(hist)}
    full = core_decisions(rows)
    if full["joint"] != full["G"]:
        raise AssertionError("Normalization changed G decisions")
    checks = 0
    for day in range(len(rows)):
        truncated = core_decisions(rows[:day] + [((), ())])
        for name in full:
            if full[name][:day+1] != truncated[name]:
                raise AssertionError((day, name))
            checks += 1
    return {"prefix_checks": checks, "methods": sorted(full)}
