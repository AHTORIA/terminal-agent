"""Bounded feature-only reads of an already authenticated MPAB tarball.

The tar stream includes scoring files. Only this release's plan and its exact
feature members can reach extractfile(). No member is materialised on disk.
"""
from __future__ import annotations

from gzip import GzipFile
from hashlib import sha256
from io import BytesIO
import re
import tarfile

MAX_TAR = 64 * 1024 * 1024
MAX_ENTRIES = 10_000
MAX_MEMBER = 2_000_000
SCHEDULE = "session/run_plan.yaml"


def require(ok, why):
    if not ok:
        raise ValueError(why)


class Limited:
    """Cap the whole inflated stream, including padding and skipped members."""

    def __init__(self, fh):
        self.fh = fh
        self.left = MAX_TAR

    def read(self, n):
        chunk = self.fh.read(min(n, self.left + 1))
        self.left -= len(chunk)
        require(self.left >= 0, "Expanded archive too large")
        return chunk


def _scan(blob, mp, prefix, wanted):
    found = {}
    seen = set()
    features = set()
    require(all(mp._FEATURES.fullmatch(name) for name in wanted), "Unapproved feature")
    with GzipFile(fileobj=BytesIO(blob), mode="rb") as fh:
        stream = Limited(fh)
        # A single tar block keeps any non-padding trailer observable.
        with tarfile.open(fileobj=stream, mode="r|", bufsize=512) as archive:
            for member in archive:
                name = member.name
                require(len(seen) < MAX_ENTRIES and name not in seen, "Duplicate or excessive entries")
                seen.add(name)
                require(member.type in (tarfile.REGTYPE, tarfile.AREGTYPE)
                        and not member.linkname and member.sparse is None
                        and 0 <= member.size <= MAX_TAR, "Unexpected member type or size")
                require(len(name) <= 512 and name.startswith(prefix)
                        and re.fullmatch(r"[A-Za-z0-9._/-]+", name)
                        and not set(name.split("/")).intersection({"", ".", ".."}),
                        "Unexpected member path")
                key = name[len(prefix):]
                if not mp._FEATURES.fullmatch(key):
                    continue
                features.add(key)
                if key not in wanted:
                    continue
                require(0 < member.size < MAX_MEMBER and not mp._LABELS.fullmatch(key),
                        "Unexpected feature")
                with archive.extractfile(member) as record:
                    raw = record.read(MAX_MEMBER)
                require(len(raw) == member.size, "Truncated feature")
                found[key] = raw.decode("utf-8")
        # Exercise the CRC even on a final block skipped by tarfile.
        while tail := stream.read(65536):
            require(not tail.strip(b"\0"), "Additional data after tar terminator")
    require(found.keys() == wanted, "Incomplete set of approved features")
    return found, features


def audit(blob, actor, suite):
    """Return only replay-compatible fingerprints and counts, never a model input."""
    mp = suite.mp
    require(actor in mp.HASHES and sha256(blob).hexdigest() == mp.HASHES[actor],
            "Unrecognised archive")
    prefix = actor + "/" + mp.CONDITION + "/"
    schedule, seen = _scan(blob, mp, prefix, {SCHEDULE})
    ids, times = mp._schedule(schedule[SCHEDULE])
    history = [f"session/steps/{uid}/transcript.jsonl" for uid in ids]
    tests = [f"round_1/steps/{uid}/transcript.jsonl" for uid in mp.PROBE_IDS]
    wanted = set(history + tests)
    require(len(ids) == 99 and len(tests) == 33 and seen == wanted | {SCHEDULE},
            "Feature inventory differs from round 1")
    table, _ = _scan(blob, mp, prefix, wanted)
    # Same parsers as mp.load. No scoring interface, target path or prompt builder.
    sessions = tuple(mp._session(table[key], uid.startswith("evolv_"), False)
                     for uid, key in zip(ids, history, strict=True))
    probes = tuple(mp._probe(table[key], times[uid], False)
                   for uid, key in zip(mp.PROBE_IDS, tests, strict=True))
    return dict(features=len(seen), probes=len(probes), **suite.feature_identity(sessions, probes))
