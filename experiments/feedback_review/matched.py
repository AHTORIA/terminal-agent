"""Marginal-matched, conditionally independent comparison for R16/R17.

Supply the returned block to a model with exclusive=False. Never feed these
weights back into the matching model or derive them from observed polarity.
Removing a row requires recomputing the structure if that is the estimand.
"""
from dataclasses import replace
from functools import lru_cache
from math import fsum


@lru_cache(maxsize=16)
def _neutral(model_type, contexts, options):
    # Every neutral profile has the same mass. Only one tied family is needed.
    return model_type(contexts=contexts, options=options, shared=1., hazards=(0.,),
                      exclusive=True, repairs=True)


def equalize(block, *, contexts=2, options=2, model_type=None):
    """Return a block with one-edge marginals of the sign-free exclusive graph.

    Optional model_type lets the offline audit load historically pinned versions.
    """
    if model_type is None:
        from core.credit import Model
        model_type = Model
    block.validate(contexts, options)
    model = _neutral(model_type, contexts, options)
    neutral = replace(block, cues=tuple(replace(row, links=tuple(
        replace(e, factors=(1.,) * options, reversed_factors=()) for e in row.links
    )) for row in block.cues))
    ev = model.compile(neutral)
    rows = []
    for j, row in enumerate(block.cues):
        # The deletion and single-edge coefficients are derivatives of K.
        links = tuple(replace(edge, weight=edge.weight * ev.forced[j][k][0] / ev.value[0])
                      for k, edge in enumerate(row.links))
        outside = row.outside * ev.omitted[j][0] / ev.value[0]
        # Roundoff at the input floor 1e-6 or a null-only row is not evidence.
        if outside < row.outside and row.outside - outside < 1e-13:
            outside = row.outside
        if outside > 1. and outside - 1. < 1e-13:
            outside = 1.
        if abs(outside + fsum(e.weight for e in links) - 1.) > 1e-12:
            raise ArithmeticError("Invalid matching marginal")
        rows.append(replace(row, outside=outside, links=links))
    result = replace(block, cues=tuple(rows))
    result.validate(contexts, options)
    return result
