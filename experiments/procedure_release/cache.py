"""Read or publish immutable, external, local cache objects. No directory scans."""
from __future__ import annotations

from hashlib import sha256
import os
from pathlib import Path
import stat
from tempfile import mkstemp
from urllib.parse import unquote, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener

if __package__:
    from . import guard
else:
    import guard

BASE = guard.DATASET + "/resolve/" + guard.REVISION + "/"
PROJECT = guard.EXP.parent
SUMS_CAP = 250_000
ARCHIVE_CAP = 8_000_000
OBJECT_HOSTS = {
    "cas-server.xethub.hf.co", "cas-server.xethub-eu.hf.co",
    "transfer.xethub.hf.co", "transfer.xethub-eu.hf.co",
    "us.aws.cdn.hf.co", "us.gcp.cdn.hf.co", "cdn-lfs-us-1.hf.co", "cdn-lfs-eu-1.hf.co",
    "cas-bridge.xethub.hf.co",  # Legacy signed Xet redirects.
}


def _path(path):
    path = Path(os.path.abspath(path))
    guard.require(not str(path).startswith(("\\\\", "//")), "Use a local cache")
    for item in (*reversed(path.parents), path):
        guard.require(not item.is_symlink() and not item.is_junction(), "Linked cache entry")
    guard.require(path.resolve() == path, "Indirect cache path")
    return path


def external(path):
    path = _path(path)
    guard.require(not path.is_relative_to(PROJECT) and not PROJECT.is_relative_to(path)
                  and (not path.exists() or path.is_dir()), "Expected external cache directory")
    return path


def read(path, expected, limit):
    """None means absent. Invalid or unreadable local data is always fatal."""
    path = _path(path)
    try:
        s = path.lstat()
    except FileNotFoundError:
        return None
    guard.require(stat.S_ISREG(s.st_mode) and s.st_nlink == 1 and 0 < s.st_size <= limit,
                  "Invalid cache object")
    with path.open("rb") as f:
        guard.require(os.path.samestat(s, os.fstat(f.fileno())), "Cache object changed")
        data = f.read(limit + 1)
    guard.require(len(data) == s.st_size and sha256(data).hexdigest() == expected,
                  "Invalid cached digest or length")
    return data


def publish(path, data, expected, limit):
    """Never replace a path. A concurrent writer may only win with identical bytes."""
    guard.require(0 < len(data) <= limit and sha256(data).hexdigest() == expected,
                  "Invalid publication bytes")
    root = external(path.parent)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = external(root) / path.name
    fd, name = mkstemp(dir=root, prefix=".r14p-", suffix=".partial")
    temp = Path(name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        guard.require(read(temp, expected, limit) == data, "Staging check failed")
        try:
            if os.name == "nt":
                os.rename(temp, path)  # Windows fails if destination already exists.
                temp = None
            else:
                os.link(temp, path)  # POSIX rename would overwrite an existing file.
        except FileExistsError:
            pass
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    guard.require(read(path, expected, limit) == data, "Final object missing")


class PublicRedirect(HTTPRedirectHandler):
    """Only the exact repository path and Hugging Face's opaque object hosts."""

    def __init__(self, remote):
        self.target = urlsplit(BASE + remote).path

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urlsplit(newurl)
        host = url.hostname or ""
        direct = host == "huggingface.co" and url.path in {
            self.target, "/api/resolve-cache" + self.target.replace("/resolve/", "/")}
        path = unquote(url.path)
        cdn = (host in OBJECT_HOSTS and not {"traces", "resolve", ".."}.intersection(path.split("/"))
               and "\\" not in path)
        guard.require(url.scheme == "https" and url.port in (None, 443)
                      and url.username is None and url.password is None and not url.fragment
                      and (direct or cdn),
                      "Unexpected public redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(remote, expected, limit, actors):
    """Use the public dataset only. No environment proxy, bearer token or cookies."""
    allowed = {guard.archive_name(a): (guard.suite.mp.HASHES[a], ARCHIVE_CAP) for a in actors}
    allowed["SHA256SUMS"] = (guard.MANIFEST, SUMS_CAP)
    guard.require(bool(actors) and allowed.get(remote) == (expected, limit),
                  "Remote object not registered")
    client = build_opener(ProxyHandler({}), PublicRedirect(remote))
    with client.open(BASE + remote, timeout=45) as reply:
        guard.require(reply.status == 200, "Unexpected response status")
        data = reply.read(limit + 1)
    guard.require(len(data) <= limit and sha256(data).hexdigest() == expected,
                  "Invalid remote digest or length")
    return data
