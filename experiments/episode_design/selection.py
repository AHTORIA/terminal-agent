"""Set-valued loss for competing interpretations of a query.

No trajectory labels or identities. A reader supplies only its own proposed
minimal support and two possibly overlapping veto sets from the synthetic input.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations


@dataclass(frozen=True, slots=True)
class Interpretation:
    need: frozenset[int]      # all essential records, empty means no recall
    incompatible: frozenset[int]
    restricted: frozenset[int]

    @classmethod
    def parse(cls, raw, n):
        if type(raw) is not dict or set(raw) != {"need","incompatible","restricted"}:
            raise ValueError("Missing interpretation")
        sets = []
        for key, cap in (("need", 4), ("incompatible", 8), ("restricted", 12)):
            value = raw[key]
            if (type(value) is not list or len(value) > cap
                    or any(type(j) is not int or not 0 <= j < n for j in value)
                    or len(set(value)) != len(value)):
                raise ValueError("Invalid source proposal")
            sets.append(frozenset(value))
        if sets[0] & (sets[1] | sets[2]):
            raise ValueError("Both required and forbidden")
        return cls(*sets)


@dataclass(frozen=True, slots=True)
class Decision:
    records: tuple[int, ...]
    worst: Fraction
    considered: int


def subsets(votes, budget):
    family = {frozenset()}
    for vote in votes:
        family.update({x | vote.need for x in family if len(x | vote.need) <= budget})
    return family


def utility(chosen, vote, *, veto=149):
    # Unit is 1/100. A wrong current state is costly even when another
    # complete support happens to be present.
    yes = vote.need <= chosen if vote.need else not chosen
    vetoed = bool(chosen & (vote.incompatible | vote.restricted))
    return (100 if yes and not vetoed else 0) - veto * vetoed


def evaluate(chosen, votes, *, rho, charge, veto, hard):
    if hard and any(chosen & v.restricted for v in votes):
        return None
    rewards = [utility(chosen, v, veto=veto) for v in votes]
    value = (1-rho)*Fraction(sum(rewards), len(rewards)) + rho*min(rewards)
    return value - charge*len(chosen)


def solve(votes, *, rho=Fraction(1, 4), charge=4, veto=149, hard=True, budget=4):
    """Maximize the worst expected reward over a finite contamination set."""
    if (not votes or type(rho) not in (Fraction,int) or not 0 <= rho <= 1 or charge <= 0 or veto < 0
            or type(budget) is not int or not 0 <= budget <= 4):
        raise ValueError("Invalid set decision")
    family = subsets(votes, budget)
    best = None
    for chosen in family:
        result = evaluate(chosen, votes, rho=rho, charge=charge, veto=veto, hard=hard)
        if result is not None:
            item = (result, -len(chosen), tuple(sorted(chosen, reverse=True)))
            if best is None or best < item:
                best = item
    return Decision(tuple(sorted(best[-1])), best[0], len(family))


def top_frequencies(votes, *, strict=True, hard=False):
    union = set().union(*(v.need for v in votes))
    scores = {i: sum(i in v.need for v in votes) for i in union}
    options = sorted(scores, key=lambda i: (scores[i], i), reverse=True)
    options = [i for i in options if (not strict or scores[i] > len(votes)/2)
               and (not hard or not any(i in v.restricted for v in votes))]
    return sorted(options[:4])


def veto_count(votes):
    """The exact three-vote simplification, derived before formal testing.

    This implementation enumerates combinations of individual *rows*, not
    unions of whole candidate sets. Ordering breaks remaining ties by recency.
    """
    if len(votes) != 3:
        raise ValueError("The reduction is for three votes")
    proposed = set().union(*(v.need for v in votes))
    bad = set().union(*(v.restricted | v.incompatible for v in votes))
    pool = sorted(proposed - bad, reverse=True)

    def key(s):
        chosen = frozenset(s)
        satisfied = sum((v.need <= chosen if v.need else not chosen) for v in votes)
        return satisfied, -len(s), s

    winner = max((s for k in range(5) for s in combinations(pool,k)), key=key)
    return sorted(winner)


def controls(votes):
    return dict(direct=sorted(votes[0].need), temporal=sorted(votes[1].need),
                challenge=sorted(votes[2].need),
                union=top_frequencies(votes, strict=False),
                majority=top_frequencies(votes),
                restricted_majority=top_frequencies(votes, hard=True),
                robust=list(solve(votes).records),
                veto_count=veto_count(votes),
                average=list(solve(votes, rho=0).records),
                no_exclusion=list(solve(votes, hard=False).records),
                no_damage=list(solve(votes, veto=0).records))


def exhaustive(k=600):
    from random import Random
    rng = Random(36001)
    cases = 0
    for _ in range(k):
        n = rng.randrange(1, 10)
        rows = []
        for _ in range(rng.randrange(1, 6)):
            perm = rng.sample(range(n), n)
            p = rng.randrange(min(4, n)+1)
            q = rng.randrange(p, n+1)
            r = rng.randrange(q, n+1)
            rows.append(Interpretation(frozenset(perm[:p]), frozenset(perm[p:q]), frozenset(perm[q:r])))
        kw = dict(hard=rng.randrange(2) == 1, rho=Fraction(rng.randrange(7),6),
                  charge=rng.randrange(1,10), veto=rng.randrange(0,230))
        limit = rng.randrange(5)
        opt = solve(rows, budget=limit, **kw)
        optimum = max((value,-k,tuple(reversed(indices))) for k in range(limit+1)
                      for indices in combinations(range(n), k)
                      if (value := evaluate(frozenset(indices), rows, **kw)) is not None)
        if (opt.worst, -len(opt.records), tuple(reversed(opt.records))) != optimum:
            raise AssertionError("Set-program oracle mismatch")
        cases += 1
    return cases


if __name__ == "__main__":
    print(exhaustive())
