"""Position-aware and marginal-matched controls, with no latent labels in scope."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/"relative"), str(HERE.parent/"feedback"), str(HERE.parent)]
from predict import centered
from players import Model, evidence, mode, direct, ROOT
from core.cycles import PairFilter, Row
from core.relative import RelativeFilter
from feedback_review.matched import equalize


def measure(observed, *, kind="joint", shared=.5, histories=True):
    m = Model(exclusive=kind=="joint", shared=shared)
    pairs = PairFilter(m,learn_positions=histories)
    separate = RelativeFilter(m)
    estimators = {
        "G": (separate,0.), "H": (separate,1.), "mix":(separate,None),
        "pair_G":(pairs,(0.,0.)), "pair_H":(pairs,(0.,1.)), "J":(pairs,(1.,1.)),
        "pair":(pairs,None), "slot_only":(pairs,(1.,0.))}
    choices,confidence = {k:[] for k in estimators},{k:[] for k in estimators}
    for moves,cues in observed:
        for k,(est,rate) in estimators.items():
            old = choices[k][-1] if choices[k] else (0,0)
            scores = tuple(2*est.forecast(c,rate=rate)[1]-1 for c in (0,1))
            choices[k].append(tuple(mode(v,w) for v,w in zip(scores,old)))
            confidence[k].append(scores)
        signals = tuple(y for y,src,_ in cues if src)
        b = evidence(moves,cues)
        if kind=="matched":
            b = equalize(b)
        elif kind not in ("joint","independent"):
            raise ValueError(kind)
        pairs.add(Row(b,signals))
        separate.add(b,signals)
    info = dict(j_peak=round(pairs.peak_log_e,9),h_peak=round(separate.maximum_log_e,9),
                pairs=pairs.pairs, variable=pairs.variable_pairs, informative=pairs.informative_pairs,
                mixture=[round(w,8) for w in pairs.mixture_weights()])
    return choices,confidence,info


def predict(observed):
    from feedback_bias.comparator import predict as external
    from feedback_order.comparator import measure as order
    decisions,confidence,proof = measure(observed)
    for suffix, config in (("matched",dict(kind="matched")), ("ind",dict(kind="independent")),
                           ("local",dict(shared=0.)),("fixed",dict(histories=False))):
        other,scores,notes=measure(observed,**config)
        keep = ("pair",) if suffix=="fixed" else ("G","H","mix","J","pair")
        for k in keep:
            decisions[k+"_"+suffix]=other[k]
            confidence[k+"_"+suffix]=scores[k]
    extra,signal,_ = order(observed)
    if not extra or not all(k.startswith("r19x_") for k in extra):
        raise ValueError("Missing independent comparison")
    decisions.update(extra)
    confidence.update(signal)
    decisions.update(external(observed))
    decisions["centered"]=centered(observed)
    decisions.update(direct(observed))
    return decisions,confidence,proof
