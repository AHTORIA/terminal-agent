"""Acquire only the archives named by an independently pinned R14P-3 plan."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SUMS = "SHA256SUMS"
TRANSFERRING = ContextVar("transferring", default=False)


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--plan", type=Path, required=True, help="R14P-3 registration JSON")
    parser.add_argument("--sha256", type=str.lower, required=True, help="previously recorded SHA-256 of the plan")
    parser.add_argument("--release", action="store_true", required=True,
                        help="explicitly authorise every actor in this plan")
    parser.add_argument("--root", type=Path, required=True, help="external local cache")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="validate the cache without writes or network")
    mode.add_argument("--sums-from", type=Path, help="seed the checksum from a local SHA256SUMS")
    flags = [token.partition("=")[0] for token in argv if token.startswith("--")]
    if len(flags) != len(set(flags)):
        parser.error("Do not repeat options")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse(sys.argv[1:])
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")

    def network_scope(event, _):
        if event in {"socket.bind", "subprocess.Popen"}:
            raise RuntimeError("No serving or subprocesses")
        if event in {"socket.connect", "socket.getaddrinfo", "urllib.Request"}:
            if args.offline or not TRANSFERRING.get():
                raise RuntimeError("Offline verification")

    sys.addaudithook(network_scope)
    sys.path.insert(0, str(HERE))
    import approved
    import cache
    import guard
else:
    from . import approved, cache, guard


class Rejected(ValueError):
    """Only non-sensitive diagnostics leave the check."""


@contextmanager
def stage(name):
    try:
        yield
    except Exception as exc:
        raise Rejected(f"Release rejected at {name} ({type(exc).__name__})") from None


def fingerprints():
    return {name: guard.code_hash(HERE / name)
            for name in ("approved.py", "cache.py", "fetch.py", "guard.py")}


def release(options):
    with stage("plan and source identity"):
        guard.require(options.release is True, "Explicit release required")
        actors = guard.registration(options.plan, options.sha256)
        source = fingerprints()

    def recheck():
        guard.require(actors == guard.registration(options.plan, options.sha256)
                      and source == fingerprints(), "Registration changed")

    def retrieve(remote, expected, limit):
        guard.require(not options.offline, "Offline verification")
        token = TRANSFERRING.set(True)
        try:
            return cache.download(remote, expected, limit, actors)
        finally:
            TRANSFERRING.reset(token)

    with stage("existing cache"):
        root = cache.external(options.root)
        manifest = cache.read(root / SUMS, guard.MANIFEST, cache.SUMS_CAP)
        seed = None
        if options.sums_from is not None:
            guard.require(not options.offline and options.sums_from.name == SUMS,
                          "Expected local SHA256SUMS")
            seed = cache.read(options.sums_from, guard.MANIFEST, cache.SUMS_CAP)
            guard.require(seed is not None, "Missing checksum seed")
        if manifest is not None:
            guard.check_sums(manifest)
        # Check all existing requested objects before any network request.
        digests = {a: guard.suite.mp.HASHES[a] for a in actors}
        stored = {a: cache.read(root / (a + ".tar.gz"), digests[a], cache.ARCHIVE_CAP)
                  for a in actors}
        guard.require(not options.offline or (manifest is not None and all(stored.values())),
                      "Incomplete offline cache")

    with stage("public checksum registry"):
        origin = "cache"
        if manifest is None:
            recheck()
            origin = "local-seed" if seed is not None else "public"
            manifest = seed if seed is not None else retrieve(SUMS, guard.MANIFEST, cache.SUMS_CAP)
            guard.check_sums(manifest)
            recheck()
            cache.publish(root / SUMS, manifest, guard.MANIFEST, cache.SUMS_CAP)

    rows = []
    for actor in actors:
        path = root / (actor + ".tar.gz")
        expected = digests[actor]
        blob = stored[actor]
        with stage("archive retrieval for " + actor):
            recheck()
            if blob is None:
                blob = retrieve(guard.archive_name(actor), expected, cache.ARCHIVE_CAP)
            guard.require(sha256(blob).hexdigest() == expected and len(blob) <= cache.ARCHIVE_CAP,
                          "Archive mismatch")
        with stage("feature inventory for " + actor):
            summary = approved.audit(blob, actor, guard.suite)
        with stage("archive publication for " + actor):
            if stored[actor] is None:
                recheck()
                cache.publish(path, blob, expected, cache.ARCHIVE_CAP)
            rows.append(dict(actor=actor, sha256=expected, bytes=len(blob),
                             source="public" if stored[actor] is None else "cache", **summary))

    with stage("final verification"):
        recheck()
        guard.require(cache.read(root / SUMS, guard.MANIFEST, cache.SUMS_CAP) == manifest,
                      "Checksum file disappeared")
        for actor in actors:
            guard.require(cache.read(root / (actor + ".tar.gz"), digests[actor], cache.ARCHIVE_CAP)
                          is not None, "Missing final archive")
    return dict(format="R14P-3-access-v1", plan_sha256=options.sha256, source_sha256_lf=source,
                revision=guard.REVISION, registry_sha256=guard.REGISTRY, checksum_sha256=guard.MANIFEST,
                checksum_source=origin, offline=options.offline, archives=rows)


if __name__ == "__main__":
    try:
        print(json.dumps(release(args), sort_keys=True))
    except Rejected as error:
        sys.exit(str(error))
