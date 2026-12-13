"""Execute selected, byte-pinned upstream methods with two injected backends.

No executable module-level statements, imports, hosted SDKs, remote-code loading,
pickle helpers, answer prompts or upstream loggers are executed.
"""
from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
import json
import logging
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
import uuid

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from common import BACKEND, EVAL, PLAN, require, sha


def pinned(source: Path, group, filename, selected, bindings):
    """Names map to None for a whole definition, or a collection of unmodified methods."""
    raw = (source / group / filename).read_bytes()
    expected = PLAN["upstream"][group]["files"][filename]
    require(sha(raw) == expected, "Upstream source differs from audited version")
    tree = ast.parse(raw, filename)
    definitions = []
    for node in tree.body:
        if not isinstance(node, (ast.ClassDef, ast.FunctionDef)) or node.name not in selected:
            continue
        allowed = selected[node.name]
        if allowed is not None:
            node.body = [m for m in node.body if isinstance(m, ast.FunctionDef) and m.name in allowed]
            require({m.name for m in node.body} == set(allowed), "Missing upstream method")
        definitions.append(node)
    require({n.name for n in definitions} == set(selected), "Missing upstream definition")
    tree.body = definitions
    # A pinned definition is allowed to refer only to this small set of runtime names.
    blocked = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "input"}
    for node in ast.walk(tree):
        require(not isinstance(node, (ast.Import, ast.ImportFrom)), "Unexpected nested import")
        require(not (isinstance(node, ast.Name) and node.id in blocked), "Unexpected built-in")
    env = dict(__name__="amem_pinned", Any=Any, Dict=Dict, List=List, Optional=Optional, Tuple=Tuple,
               datetime=datetime, uuid=uuid, dataclass=dataclass, np=np, re=re, json=json,
               cosine_similarity=cosine_similarity, print=lambda *a, **kw: None)
    env.update(bindings)
    exec(compile(tree, filename, "exec", dont_inherit=True), env)
    return SimpleNamespace(**{name: env[name] for name in selected})


def parser(source):
    return pinned(source, "paper", "load_dataset.py", {
        "Turn": None, "Session": None, "Conversation": None,
        "parse_conversation": None, "parse_session": None,
    }, {}).parse_conversation


class LocalEmbeddings:
    """An in-memory SentenceTransformer.encode adapter, one string per ONNX call."""
    def __init__(self, root: Path):
        from encoders import Encoder
        self.model = Encoder(root, BACKEND["encoder"], threads=BACKEND["threads"],
                             max_tokens=BACKEND["max_tokens_encoder"])
        self.is_question = False
        self.cache = {}
        self.requests = Counter()
        self.misses = Counter()
        self.truncated = Counter()

    def get_config_dict(self):
        return {"model_name": BACKEND["encoder"]}

    def encode(self, rows):
        key = "question" if self.is_question else "memory"
        result = []
        for text in rows:
            identity = (self.is_question, text)
            self.requests[key] += 1
            if identity not in self.cache:
                prior = self.model.truncated
                vector = self.model.encode([text], query=self.is_question, batch=1)[0]
                require(vector.dtype == np.float32 and vector.shape == (384,), "Unexpected BGE output")
                self.truncated[key] += self.model.truncated - prior
                self.cache[identity] = vector
                self.misses[key] += 1
            result.append(self.cache[identity])
        return np.stack(result)

    def statistics(self):
        return dict(lookups=dict(self.requests), onnx_calls=dict(self.misses), truncated=dict(self.truncated))


def paper(source, encoder, client):
    class Controller:
        def __init__(self, *args, **kwargs):
            self.llm = client

    def embed(name):
        require(name in {"all-MiniLM-L6-v2", BACKEND["encoder"]}, "Unexpected embedding request")
        return encoder

    counts = Counter()
    api = pinned(source, "paper", "memory_layer.py", {
        "as_index": None, "valid_link": None, "note_document": None, "MemoryNote": None,
        "SimpleEmbeddingRetriever": {"__init__", "add_documents", "search", "update_document"},
        "AgenticMemorySystem": None,
    }, dict(LLMController=Controller, SentenceTransformer=embed, FAILURES=counts))
    frontend = pinned(source, "paper", "test_advanced.py", {
        "advancedMemAgent": {"__init__", "add_memory", "retrieve_memory", "generate_query_llm"}
    }, dict(AgenticMemorySystem=api.AgenticMemorySystem, LLMController=Controller))
    agent = frontend.advancedMemAgent("lab-local", "loopback", EVAL["anchor_k"], 0.0,
                                     refresh_index=EVAL["refresh_index"])
    state = agent.memory_system
    require(state.evo_threshold == EVAL["evo_threshold"], "Different consolidation threshold")
    # Passive snapshot before the original method mutates tags or neighbours.
    initial = []
    process = state.process_memory

    def observe(note):
        initial.append(api.note_document(note))
        return process(note)

    state.process_memory = observe
    return SimpleNamespace(api=api, agent=agent, state=state, initial=initial, failures=counts)


def exact_trace(engine, query, anchors):
    """Find linked turn positions and check the full reconstructed text byte-for-byte."""
    k = EVAL["anchor_k"]
    notes = tuple(engine.state.memories.values())
    positions = []
    for pos in anchors:
        positions.append(int(pos))
        links = [int(i) for i in notes[pos].links if engine.api.valid_link(i, len(notes))]
        # Upstream checks its counter after appending the link (allows k+1 links per anchor).
        positions.extend(links[:k + 1])

    def line(note):
        return (f"talk start time:{note.timestamp}memory content: {note.content}"
                f"memory context: {note.context}memory keywords: {note.keywords}"
                f"memory tags: {note.tags}\n")

    expected = "".join(line(notes[i]) for i in positions)
    actual = engine.agent.retrieve_memory(query, k=k)
    require(expected == actual, "Linked source trace did not match the upstream returned context")
    return positions


def engineering(source, retriever_factory, client):
    """Only for the isolated engineering API diagnostic with a scripted retriever."""
    class Controller:
        def __init__(self, *args, **kwargs):
            self.llm = client
    api = pinned(source, "official", "agentic_memory/memory_system.py",
                 {"MemoryNote": None, "AgenticMemorySystem": None},
                 dict(ChromaRetriever=retriever_factory, LLMController=Controller,
                      logger=logging.getLogger("arc.amem.engineering")))
    return api.AgenticMemorySystem(llm_backend="loopback", llm_model="scripted")
