"""Oblivious R36 offline ranking arms. Each call sees a single history.

Never hand an unfiltered product database to this experiment. The public
synthetic benchmark explicitly allows selectors to inspect the provided rows.
"""
from __future__ import annotations

from datetime import date
from math import isfinite
from time import perf_counter_ns
import re
import unicodedata
from pathlib import Path

from core.episode_choice import Quote, Signals, choose, signals
from core import episode_book as book
from core.episode_encoder import load_encoder
from encoders import Encoder, RERANK, BGE_ZH
from rank_bm25 import BM25Okapi
from episode_challenger.rival import select as rival

BASIC = ("empty","last4","bm25","dense","cross1","cross4","rrf","cross_adaptive","rival")
GRAPH = ("forest","unary","no_cost","no_bonus","bonus_only","nominal")
SCOPE = ("scope_forest","scope_unary","scope_dense","scope_cross","scope_nominal")
CPU = BASIC + GRAPH + SCOPE + ("hybrid_forest","hybrid_unary","hybrid_nominal")


def tokenized(text):
    spans = re.findall(r"[\u3400-\u9fff]+|[a-z0-9]+", unicodedata.normalize("NFKC", text).lower())
    seq = []
    for part in spans:
        if part.isascii():
            seq.append(part)
        else:
            seq.extend(part)
            seq.extend(part[i:i+2] for i in range(len(part)-1))
    return seq or ["<empty>"]


def rank(scores, pool):
    return sorted(pool, key=lambda i:(scores[i],i), reverse=True)


def top(scores, pool, k=4):
    return sorted(rank(scores, pool)[:k])


def rrf(scores, pool):
    result = [0.] * len(scores[0])
    for column in scores:
        for j,i in enumerate(rank(column,pool)):
            result[i] += 1/(60+j+1)
    return top(result, pool)


def eligible(texts, query):
    """A projection of the Echo withholding rules, not a full app run.

    The projection has no SQL, settings, retry policy or user clicks. Its
    purpose is to compare selectors on a common conservative access set.
    """
    if book.expose_current_only(query):
        return []
    pool = []
    for i, text in enumerate(texts):
        if book.intention(text) == "pause" or book.revision(text):
            pool.clear()
        if book.expose_current_only(text) and not book.revision(text):
            continue
        if (book.management.private_turn(text) or book.management.contains_code(text)
                or book.management.memory_action(text) or len(text)>book.LENGTH):
            continue
        pool.append(i)
    return pool[-book.SCAN:]


def hybrid(x, cross):
    """Keep all edges and change only the relevance input to the search."""
    replacement = tuple(.51 + .044*max(-5.,min(6.,s)) for s in cross)
    return Signals(tuple(.38*a + .62*b for a,b in zip(x.similarity,replacement,strict=True)),
                   x.related, x.exact, x.names)


def run_graph(rows, query, features, arm):
    return list(choose(rows, query, measurements=features, variant=arm).selected.indices)


class Rankers:
    def __init__(self, encoders):
        self.encoder = load_encoder(str(Path(encoders)/BGE_ZH))
        self.reranker = Encoder(Path(encoders), RERANK, threads=1, max_tokens=240)

    def __call__(self, obs, *, saved=None):
        """Return all decisions, stage costs and score traces for one input.

        Model calls are shared only inside this observation. A filtered input
        is embedded again to avoid a change of padding / quantization scales.
        """
        texts = [r["text"] for r in obs["history"]]
        rows = [Quote(date.fromisoformat(r["date"]),r["text"]) for r in obs["history"]]
        q = obs["current"]["text"]
        pool = list(range(len(rows)))
        outputs = {"empty": [], "last4": pool[-4:]}
        ns = {}
        def measure(key, f, *args):
            begin = perf_counter_ns()
            value = f(*args)
            ns[key] = perf_counter_ns()-begin
            return value

        def bm25():
            fit = BM25Okapi([tokenized(text) for text in texts])
            return fit.get_scores(tokenized(q)).tolist()

        sparse = measure("sparse", bm25)
        outputs["bm25"] = top(sparse,pool)
        def features(selected, prefix):
            if not selected:
                return Signals((),(),(),())
            if saved is None:
                return signals(selected,q,self.encoder)
            lexical = signals(selected,q)
            scores = saved[prefix+"cosine"]
            pair = saved[prefix+"pair"]
            if len(scores)!=len(selected) or len(pair)!=len(selected) or any(
                    len(line)!=i or not all(isfinite(x) for x in line) for i,line in enumerate(pair)):
                raise ValueError("Invalid saved similarity graph")
            return Signals(tuple(scores),tuple(tuple(r) for r in pair),lexical.exact,lexical.names)

        x = measure("features", features, rows, "")
        outputs["dense"] = top(x.similarity,pool)

        def rerank(indices):
            if not indices:
                return []
            scores = (self.reranker.scores([(q,texts[i]) for i in indices],batch=8).tolist() if saved is None
                      else saved["cross" if indices==pool else "filtered_cross"])
            if len(indices) != len(scores) or not all(isfinite(s) for s in scores):
                raise ValueError("Invalid cross encoder output")
            return scores

        cross = measure("cross",rerank,pool)
        matrix = [[1. if i==j else x.related[max(i,j)][min(i,j)] for i in pool] for j in pool]
        try:
            outputs["rival"] = measure("rival",rival,obs,list(x.similarity),cross.copy(),matrix)
            rival_error = None
        except Exception as exc:
            outputs["rival"], rival_error = None, type(exc).__name__
        outputs["cross1"] = top(cross,pool,1)
        outputs["cross4"] = top(cross,pool)
        outputs["rrf"] = rrf((sparse,x.similarity,cross),pool)
        outputs["cross_adaptive"] = [i for i in outputs["cross4"] if cross[i] >= -2.0]
        for v in GRAPH:
            outputs[v] = measure(v,run_graph,rows,q,x,v)
        h = hybrid(x,cross)
        for v in ("forest","unary","nominal"):
            key = "hybrid_"+v
            outputs[key] = measure(key,run_graph,rows,q,h,v)

        allowed = measure("withhold",eligible,texts,q)
        kept = [rows[i] for i in allowed]
        index = list(range(len(kept)))
        convert = lambda indices:[allowed[i] for i in indices]
        if allowed == pool:
            scoped, filtered = x, cross
        else:
            scoped = measure("filtered_features",features,kept,"filtered_")
            filtered = measure("filtered_cross",rerank,allowed)
        outputs["scope_cross"] = convert(top(filtered,index))
        outputs["scope_dense"] = convert(top(scoped.similarity,index))
        for v in ("forest","unary","nominal"):
            key = "scope_"+v
            ids = measure(key,run_graph,kept,q,scoped,v)
            outputs[key] = convert(ids)
        if set(outputs)!=set(CPU):
            raise ValueError("Incomplete CPU panel")
        trace = dict(rival_error=rival_error, sparse=sparse, cosine=x.similarity, cross=cross, allowed=allowed,
                     pair=x.related, filtered_pair=scoped.related,
                     filtered_cross=filtered, filtered_cosine=scoped.similarity)
        return outputs, dict(ns=ns,trace=trace)


def replay(obs, trace):
    """No model calls. Reconstruct rankings using only the saved encoder scores."""
    empty = Rankers.__new__(Rankers)
    return empty(obs,saved=trace)
