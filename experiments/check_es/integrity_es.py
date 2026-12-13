"""Independent receipt audit for the released ES-MemEval synthetic projection only."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FROZEN = "41e16200452bdfb19963eb415afd142bcc88b02b2cfd945ae4a9953748b0e58a"
MEMBERS = {
    "dev": "3cf14166dfab69d25f418df94cbca1b8d4a4193862b7493e691a889711f0e03a",
    "holdout": "a890baaa14da4ea06c5e139a1ab4f87f00b0c7b4918e95a4779f053ed9095ae4",
}
SHAPE = {"dev": (6, 333, 107, 1202), "holdout": (12, 694, 209, 2326)}


def require(ok, context):
    if not ok:
        raise ValueError(context)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(file):
    return sha(file.read_bytes().replace(b"\r\n", b"\n"))


def document(file, expected=None, *, raw_bytes=False):
    data = file.read_bytes()
    if not raw_bytes:
        data = data.replace(b"\r\n", b"\n")
    require(not expected or sha(data) == expected, "Unexpected receipt bytes in " + file.name)
    return json.loads(data)


def r09(split, suffix=""):
    folder = RESULTS / "r09"
    if split == "holdout":
        folder /= split
    return folder / (split + suffix + ".json")


def lock_check():
    lock = document(ROOT / "experiments/competition/frozen.json", FROZEN)
    sources = lock["sources"]["sources_sha256_lf"]
    require(len(sources) == 23 and len(lock["development"]) == 10, "Freeze changed")
    for item, expected in sources.items():
        require(digest(ROOT / item) == expected, "Changed frozen source " + item)
    for name, expected in lock["development"].items():
        require(digest(RESULTS / "r09" / name) == expected, "Changed development result " + name)
    parents = document(r09("holdout", "-audit"))["parents"]
    require(len(parents) == 9, "Incomplete held-out receipts")
    for name, expected in parents.items():
        require(name == Path(name).name and name.startswith("holdout"), "Unexpected receipt name")
        require(digest(r09("holdout").parent / name) == expected, "Changed held-out parent " + name)
    return dict(freeze=FROZEN, sources=len(sources), dev_outputs=10, holdout_parents=9,
                holdout_audit=digest(r09("holdout", "-audit")),
                esm=digest(RESULTS / "esmemeval/holdout.json"),
                r04=digest(RESULTS / "r04-esm-holdout/summary.json"))
