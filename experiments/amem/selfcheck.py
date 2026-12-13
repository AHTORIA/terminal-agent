"""Synthetic adapter diagnostics. No public examples or real generation requests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CONTRACT_SHA, canonical, guards, limit_environment, read, require,
                    save, sha, stamp, verify_encoder, verify_sources)
from requests_local import AbortRun, Ledger, TimeLimit, request_kind


class ChromaFixture:
    """Newest first on purpose. Record the actual ids exposed to evolution."""
    def __init__(self, **kwargs):
        self.client = SimpleNamespace(reset=lambda: None)
        self.docs = {}
        self.last = []

    def add_document(self, document, metadata, doc_id):
        self.docs[doc_id] = (document, metadata)

    def search(self, query, k):
        ids = list(reversed(self.docs))[:k]
        self.last = ids
        return {"ids": [ids], "metadatas": [[self.docs[i][1] for i in ids]],
                "distances": [list(range(len(ids)))]}


class EngineeringScript:
    def __init__(self):
        self.calls = []
        self.change = False

    def get_completion(self, prompt, response_format):
        kind = request_kind(response_format)
        self.calls.append(kind)
        if kind == "analyze":
            return '{"keywords":["toy"],"context":"demo","tags":["sample"]}'
        return json.dumps(dict(should_evolve=self.change, actions=["strengthen", "update_neighbor"],
                               suggested_connections=["0"], new_context_neighborhood=["changed"],
                               new_tags_neighborhood=[["changed"]], tags_to_update=["changed"]))


def library_checks(source):
    from official_adapter import engineering
    script = EngineeringScript()
    eng = engineering(source, ChromaFixture, script)
    for i in range(7):
        eng.add_note("toy-" + str(i), id="n" + str(i), time="200001010000")
    require(script.calls == ["evolve"] * 6, "Unexpected automatic analysis in library")
    script.change = True
    eng.add_note("toy-7", id="n7", time="200001010000")
    shown = eng.retriever.last
    require(shown == ["n6", "n5", "n4", "n3", "n2"], "Scripted neighbor mismatch")
    require(eng.memories["n0"].context == "changed" and eng.memories["n6"].context == "General",
            "Unexpected neighbor identity behavior")
    require(eng.memories["n7"].links == ["0"] and "0" not in eng.memories, "Unexpected id binding")
    require(eng.retriever.docs["n7"][0] == "toy-7", "Library payload contains metadata")
    # Supply a deliberately valid link, isolating truncation from the id issue.
    eng.memories["n7"].links = ["n0"]
    displayed = [m["id"] for m in eng.search_agentic("toy", 2)]
    require(displayed == ["n7", "n6"], "Expected a full root list before truncation")
    require(eng.analyze_content("toy")["context"] == "demo", "Separate analysis call failed")
    return dict(synthetic=True, auto_analyze_calls=0, evolution_calls=7, offered_ids=shown,
                modified_id="n0", unresolved_neighbor_position=True,
                manually_valid_link="n0", k2_returned=displayed, explicit_analyze_calls=1)


def fake_reply(request):
    kind = request_kind(request["response_format"])
    if kind == "analyze":
        return dict(context="fictional local fixture", tags=["example", "object", "test"],
                    keywords=["toy", "color", "label"])
    if kind == "keywords":
        return dict(keywords="test, toy, color")
    positions = [int(n) for n in re.findall(r"memory index:(\d+)", request["messages"][1]["content"])]
    return dict(should_evolve=True, actions=["strengthen", "update_neighbor"],
                suggested_connections=positions[:1] if positions else [999],
                new_context_neighborhood=["changed fixture"] * len(positions),
                new_tags_neighborhood=[["edited"]] * len(positions), tags_to_update=["strong"])


def mock_transport(ledger, stack, mode="success"):
    import httpx
    from local_endpoint import RequestMeter
    meter = RequestMeter()

    def respond(req):
        if mode == "failure":
            return httpx.Response(503, json={"temporary": True})
        content = "{" if mode == "malformed" else json.dumps(fake_reply(json.loads(req.content)))
        return httpx.Response(200, json={"usage": {"prompt_tokens": 1, "completion_tokens": 1},
                                        "choices": [{"message": {"content": content},
                                                     "finish_reason": "stop"}]})

    http = stack.enter_context(httpx.Client(transport=httpx.MockTransport(respond), trust_env=False,
                                          event_hooks={"request": [meter.start], "response": [meter.finish]}))
    ledger.attach("http://127.0.0.1:8877/v1", "synthetic", meter, http)


def must_stop(action, error=AbortRun):
    try:
        action()
    except error:
        return
    raise AssertionError("Expected an explicit abort")


def toy_checks(source, root, work):
    from contextlib import ExitStack
    from bench import run_block
    from official_adapter import LocalEmbeddings, paper
    from protocol_metrics import evaluate
    from public_data import Target
    from score import paired, verify_primary

    enc = LocalEmbeddings(root)
    data = (tuple(f"An imaginary paper kite bears number {i}." for i in range(101)),
            tuple(f"2000-01-01 {i:03d}" for i in range(101)), ("Which toy?", "What color?"))
    ledger = Ledger(work / "mock", "fixture-v1")
    with ExitStack() as stack:
        mock_transport(ledger, stack)
        result = run_block(source, data, enc, ledger, 0, lambda *args: None)
    require(len(ledger.rows) == 204, "Synthetic call count")
    notes = result["notes"]
    require(notes["evolutions"] == 101 and notes["consolidations"] == 1, "Threshold path not exercised")
    require(notes["edges"] == 100 and notes["failures"] == {"invalid_link": 1}, "Link validation")
    require(notes["neighbor_changes"] > 0 and notes["new_note_tag_changes"] == 101, "Evolution not applied")
    replay = Ledger(work / "mock", "fixture-v1", replay=True)
    copy = run_block(source, data, enc, replay, 0, lambda *args: None)
    require(replay.loaded == 204 and ledger.rows == replay.rows and copy["rows"] == result["rows"]
            and copy["notes"] == notes, "Offline cache replay drift")
    drift = Ledger(work / "mock", "fixture-v1", replay=True)
    drift.expect(0, 0, ("analyze", "evolve"))
    must_stop(lambda: paper(source, enc, drift).agent.add_memory("a different turn", "2000"))
    no_cache = Ledger(work / "empty", "fixture-v1", replay=True)
    no_cache.expect(0, 0, ("analyze", "evolve"))
    must_stop(lambda: paper(source, enc, no_cache).agent.add_memory("unseen", "2000"))
    with ExitStack() as stack:
        failure = Ledger(work / "failed_http", "fixture-v1")
        mock_transport(failure, stack, mode="failure")
        failure.expect(0, 0, ("analyze", "evolve"))
        must_stop(lambda: paper(source, enc, failure).agent.add_memory("toy", "2000"))
        require(failure.errors[0]["http_rows"][0]["http"] == 503 and not failure.rows,
                "HTTP error not counted or improperly cached")
        expired = Ledger(work / "expired", "fixture-v1", stop_at=0)
        mock_transport(expired, stack)
        expired.expect(0, 0, ("analyze", "evolve"))
        must_stop(lambda: paper(source, enc, expired).agent.add_memory("toy", "2000"), TimeLimit)
        bad = Ledger(work / "parse", "fixture-v1")
        mock_transport(bad, stack, mode="malformed")
        bad.expect(0, 0, ("analyze", "evolve"))
        engine = paper(source, enc, bad)
        engine.agent.add_memory("toy", "2000")
        require(engine.failures == {"analyze": 1, "evolve": 1}, "Native failure counters")
    target = Target("q", "demo", "1", tuple(map(str, range(12))), ("3", "11"))
    left, right = [3, 11] + list(range(4, 11)) + [1], list(range(10))
    a = evaluate(target, left, locomo=True)
    b = evaluate(target, right, locomo=True)
    verify_primary(target, left, a)
    verify_primary(target, right, b)
    require(paired([a], [b])["wins"] == 1 and b["recall10"] == .5, "Tiny paired scorer check")
    return dict(synthetic=True, mock_http_calls=len(ledger.rows), replayed=replay.loaded,
                embedding_shape=[384], embedding_counters=enc.statistics(), note_checks=notes,
                expected_abort=["changed input", "missing cache", "HTTP 503", "budget elapsed"],
                upstream_parse_failures=dict(engine.failures), small_scorer_check=True,
                mock_ranking_digest=sha(canonical(result["rows"])))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for flag in ("sources", "encoders", "work"):
        ap.add_argument("--" + flag, required=True, type=Path)
    args = ap.parse_args()
    work = args.work.resolve() / str(time.time_ns())
    source, encoders = args.sources.resolve(), args.encoders.resolve()
    limit_environment(work / "home")
    verify_sources(source)
    verify_encoder(encoders)
    import official_adapter
    import psutil
    guards(None)
    stamp0 = stamp()
    library = library_checks(source)
    fixture = toy_checks(source, encoders, work)
    mem = psutil.Process().memory_info()
    result = dict(contract=CONTRACT_SHA, synthetic=True, server_started=False, started=stamp0, ended=stamp(),
                  python_peak_mib=round(getattr(mem, "peak_wset", mem.rss) / (2 ** 20), 2),
                  library=library, paper=fixture)
    save(work / "synthetic.json", result)
    require(read(work / "synthetic.json") == result, "Failed to reload output")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
