"""Label-free, position-preserving A-MEM retrieval and matched baselines."""

from __future__ import annotations

from collections import Counter
import time

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from common import EVAL, require
from official_adapter import exact_trace, paper
from ranking import bm25, order, rrf


def official_sort(scores):
    """Match SimpleEmbeddingRetriever.search, including NumPy tie handling."""
    return np.argsort(scores)[::-1].tolist()


def signal(note):
    return note.context, tuple(note.tags)


def audit_notes(engine):
    live = list(engine.state.memories.values())
    index = engine.state.retriever
    require(len(live) == len(index.corpus) == len(index.embeddings) == len(engine.initial),
            "Memory count and embedding count disagree")
    stale, edges = 0, []
    for i, (doc, note) in enumerate(zip(index.corpus, live, strict=True)):
        for j in note.links:
            require(engine.api.valid_link(j, i), "Invalid source or future link")
            edges.append((i, int(j)))
        # Consolidation changes serialization. Compare against both upstream encodings.
        alternative = note.content + " , " + f"{note.context} {' '.join(note.keywords)} {' '.join(note.tags)}"
        stale += int(doc != engine.api.note_document(note) and doc != alternative)
    return dict(notes=len(live), edges=len(edges), distinct_edges=len(set(edges)),
                linked_anchors=len({a for a, b in edges}), stale_at_read=stale,
                evolutions=engine.state.evo_cnt,
                consolidations=engine.state.evo_cnt // engine.state.evo_threshold,
                failures=dict(engine.failures))


def ingest(engine, texts, times, ledger, number, progress):
    changed, total_changes, first_tag_changes = set(), 0, 0
    for index, (text, date) in enumerate(zip(texts, times, strict=True)):
        ledger.expect(number, index, ("analyze", "evolve"))
        previous = [signal(n) for n in engine.state.memories.values()]
        engine.agent.add_memory(text, time=date)
        ledger.finish_step()
        notes = list(engine.state.memories.values())
        require(len(notes) == index + 1 and notes[-1].content == text and notes[-1].timestamp == date,
                "Memory identity mismatch")
        first_tag_changes += int(engine.initial[-1] != engine.api.note_document(notes[-1]))
        for j, old in enumerate(previous):
            if old != signal(notes[j]):
                total_changes += 1
                changed.add(j)
        progress("ingest", index + 1)
    return dict(**audit_notes(engine), notes_with_changed_neighbors=len(changed),
                neighbor_changes=total_changes, new_note_tag_changes=first_tag_changes)


def rank(engine, encoder, texts, matrices, query):
    k = EVAL["anchor_k"]
    # Same query embedding as the original retriever. There is no batching across questions.
    query_vec = encoder.encode([query])
    score = {name: cosine_similarity(query_vec, docs)[0] for name, docs in matrices.items()}
    anchors = engine.state.retriever.search(query, k=k)
    trace = exact_trace(engine, query, anchors)
    linked = list(dict.fromkeys(trace))
    require(k <= len(linked) <= len(texts), "Linked retrieval budget invalid")
    dense = official_sort(score["dense"])
    sparse = bm25(query, texts)
    result = dict(amem=linked[:k], anchors=list(map(int, anchors)), analysis=official_sort(score["analysis"])[:k],
                  dense=dense[:k], bm25=order(sparse)[:k], rrf=order(rrf(score["dense"], sparse))[:k])
    require(set(result) == set(EVAL["methods"]), "Method contract changed")
    return dict(ranked=result, trace=trace, dense_matched=dense[:len(linked)])


def run_block(source, data, encoder, ledger, number, progress):
    """No category, labels, targets, answers, reference IDs or cross-dialogue state."""
    texts, times, questions = data
    encoder.cache.clear()
    encoder.is_question = False
    started = time.monotonic()
    engine = paper(source, encoder, ledger)
    notes = ingest(engine, texts, times, ledger, number, progress)
    ingested = time.monotonic()
    matrices = {"dense": encoder.encode(texts), "analysis": encoder.encode(engine.initial)}
    encoder.is_question = True
    rows = []
    for index, question in enumerate(questions):
        ledger.expect(number, index, ("keywords",))
        keywords = engine.agent.generate_query_llm(question)
        ledger.finish_step()
        require(type(keywords) is str, "Keyword generation did not return a string")
        variants = {"raw": question, "keywords": keywords}
        rows.append({name: rank(engine, encoder, texts, matrices, variants[name]) for name in EVAL["questions"]})
        progress("retrieve", index + 1)
    encoder.is_question = False
    require(len(engine.state.memories) == len(texts), "Probes changed memory count")
    return dict(rows=rows, notes=notes, seconds={"ingest": round(ingested - started, 3),
                                              "post_ingest": round(time.monotonic() - ingested, 3)})
