"""One injected interruption, resume, then full replay using synthetic data only.

Run from the workspace containing outputs/ and work/. No benchmark files, network
inference, server process or user profile are required. The encoder is local ONNX.
"""
from pathlib import Path
from types import SimpleNamespace
import json
import os
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (BLOCKS, canonical, guards, limit_environment, require, save, sha,
                    source_signature, stamp, verify_encoder, verify_sources)


def invented_targets(path):
    """Match the frozen shape, while using only fictitious source identifiers."""
    from public_data import Target, Probe
    require(not path.exists(), "Synthetic path must not point at data")
    for block in BLOCKS:
        ids = tuple(f"toy{i}" for i in range(block["turns"]))
        targets = []
        for idx in range(block["questions"]):
            adv = idx >= block["questions"] - block["adversarial"]
            kind = "5" if adv else str(idx % 4 + 1)
            gold = ("toy32", "toy34") if idx < block["eligible"] else ()
            if idx < block["malformed_eligible"]:
                gold = ("nonexistent",)
            targets.append(Target(f"q-{idx}", "fixture", kind, ids, gold, adv))
        yield block, [Probe(f"toy-{idx}", "") for idx in range(block["questions"])], targets


def fake(block):
    return (tuple(f"Fictional kite {i} with a label." for i in range(block["turns"])),
            tuple(f"2000-01-01 {i}" for i in range(block["turns"])),
            tuple(f"Which kite is {i}?" for i in range(block["questions"])))


def main():
    root = Path.cwd() / "work" / "phase2" / "amem"
    work = root / "dry-stress" / str(time.time_ns())
    limit_environment(work / "home")
    os.chdir(work / "home")
    guards(None)
    verify_sources(root)
    verify_encoder(root.parent / "encoders")

    import run
    import score
    from selfcheck import mock_transport
    from requests_local import Ledger, TimeLimit

    score.target_groups = invented_targets
    run.launch = lambda args, ledger, resources: mock_transport(ledger, resources)
    blocks = [fake(spec) for spec in BLOCKS]
    params = SimpleNamespace(sources=root, encoders=root.parent / "encoders", work=work,
                             data=work / "DOES_NOT_EXIST", mode="live")

    class Interrupted(Ledger):
        def _live(self, request, meta):
            if len(self.rows) == 207:
                raise TimeLimit("Simulated interruption")
            return super()._live(request, meta)

    start = time.monotonic()
    signature = source_signature()
    interrupt = Interrupted(work, "synthetic-stress")
    try:
        run.benchmark(params, blocks, interrupt, signature)
    except TimeLimit:
        require(len(interrupt.rows) == 207, "Unexpected request index")
    else:
        raise AssertionError("Interruption missing")

    resumed = Ledger(work, "synthetic-stress")
    first = run.benchmark(params, blocks, resumed, signature)
    require(len(resumed.rows) == 1880 and resumed.loaded == 207 and len(resumed.meter.rows) == 1673,
            "Resume sent the wrong requests")
    params.mode = "replay"
    replayed = Ledger(work, "synthetic-stress", replay=True)
    second = run.benchmark(params, blocks, replayed, signature)
    require(first == second and replayed.loaded == 1880, "Replay differs")
    summary = dict(synthetic=True, created=stamp(), peak_mib=run.rss_mib(),
                   seconds=round(time.monotonic() - start, 2), fake_turns=sum(len(b[0]) for b in blocks),
                   fake_queries=sum(len(b[2]) for b in blocks), interrupted=len(interrupt.rows),
                   cache_hits_on_resume=resumed.loaded, new_mock_calls=len(resumed.meter.rows),
                   replayed=replayed.loaded, exact_replay=True, no_live_model=True,
                   signature=sha(canonical(signature)), test_sha256=sha(Path(__file__).read_bytes()))
    save(work / "mock_report.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
