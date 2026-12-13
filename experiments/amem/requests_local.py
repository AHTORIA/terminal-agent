"""Local-only inference, request accounting and crash-safe deterministic replay."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import re
import time

from common import BACKEND, canonical, read, require, save, sha, stamp

SYSTEM = "You must respond with a JSON object."


class AbortRun(BaseException):
    """Upstream catches Exception. Infrastructure failures must stop the entire run."""


class TimeLimit(AbortRun):
    pass


@contextmanager
def exclusive(folder):
    """Prevent concurrent resumes. OS locks release even if a process crashes."""
    with (folder / ".lock").open("a+b") as f:
        if f.tell() == 0:
            f.write(b"1")
            f.flush()
        f.seek(0)
        if __import__("os").name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def request_kind(response_format):
    names = set(response_format["json_schema"]["schema"]["properties"])
    if names == {"keywords", "context", "tags"}:
        return "analyze"
    if names == {"keywords"}:
        return "keywords"
    if names == {"should_evolve", "actions", "suggested_connections", "new_context_neighborhood",
                 "tags_to_update", "new_tags_neighborhood"}:
        return "evolve"
    raise ValueError("Unexpected upstream schema")


def payload(prompt, response_format):
    return {
        "model": "lab-local",
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        "response_format": response_format, "temperature": BACKEND["temperature"],
        "seed": BACKEND["seed"], "max_tokens": BACKEND["max_tokens"], "stream": False,
    }


def response_stats(raw, kind):
    stats = Counter()
    try:
        obj = json.loads(raw)
        if kind == "analyze":
            stats["empty_context"] = int(not obj.get("context"))
            stats["empty_tags"] = int(not obj.get("tags"))
            stats["empty_keywords"] = int(not obj.get("keywords"))
        elif kind == "evolve":
            if obj["should_evolve"]:
                stats["positive_decisions"] = 1
                for action in ("update_neighbor", "strengthen"):
                    stats[action] = int(action in obj["actions"])
                stats["other_action"] = int(bool(set(obj["actions"]) - {"strengthen", "update_neighbor"}))
        elif kind == "keywords":
            stats["empty_query"] = int(not obj["keywords"].strip())
    except (TypeError, ValueError, KeyError, AttributeError):
        # Upstream receives the unmodified raw text, including any parsing errors.
        stats["unparsed_" + kind] = 1
    return stats


class Ledger:
    """Never persists headers, API keys, URLs, raw prompts, dataset IDs or questions.

    Only the local work directory can contain model completions. They can quote the
    original data and must never be copied to the project or shared with a provider.
    """
    def __init__(self, folder: Path, signature: str, *, replay=False, stop_at=None):
        self.folder = folder
        self.signature = signature
        self.replay = replay
        self.stop_at = stop_at
        self.url = self.key = self.meter = self.http = None
        self.rows = []
        self.loaded = 0
        self.stats = Counter()
        self.expected = None
        self.block = -1
        self.step = -1
        self.errors = []

    def attach(self, address, key, meter, http):
        require(re.fullmatch(r"http://127\.0\.0\.1:[1-9][0-9]{0,4}/v1", address) and key,
                "Only the private loopback endpoint is allowed")
        self.url = address + "/chat/completions"
        self.key, self.meter, self.http = key, meter, http

    def expect(self, block, step, kinds):
        if self.expected:
            raise AbortRun("Upstream skipped a required call")
        self.block, self.step, self.expected = block, step, list(kinds)

    def finish_step(self):
        if self.expected:
            raise AbortRun("Required call missing")

    def _live(self, request, meta):
        if self.replay or self.http is None:
            raise AbortRun("Missing cached completion during offline replay")
        if self.stop_at is not None and time.monotonic() >= self.stop_at:
            raise TimeLimit("Per-launch budget reached, use --resume")
        start = len(self.meter.rows)
        try:
            response = self.http.post(self.url, headers={"Authorization": "Bearer " + self.key},
                                      json=request)
            response.raise_for_status()
            raw = response.json()["choices"][0]["message"]["content"]
            require(type(raw) is str, "Completion is not text")
            require(len(self.meter.rows) == start + 1, "Expected exactly one HTTP request")
            usage = dict(self.meter.rows[-1])
            require(usage["http"] == 200 and isinstance(usage["input"], int)
                    and isinstance(usage["output"], int), "Missing usage or unsuccessful HTTP status")
            require(usage.get("stop") in {"length", "stop"}, "Unexpected completion status")
            return raw, usage
        except Exception as exc:
            # Never interpolate the exception value. Upstream HTTP errors may contain raw prompts.
            self.errors.append(dict(meta, error_type=type(exc).__name__, http_rows=self.meter.rows[start:]))
            raise AbortRun("Local request failed, see attempt record") from None

    def get_completion(self, prompt, response_format, temperature=0.7):
        try:
            return self._complete(prompt, response_format)
        except Exception as exc:
            self.errors.append(dict(block=self.block, step=self.step, seq=len(self.rows),
                                    error_type=type(exc).__name__))
            raise AbortRun("Completion ledger or protocol check failed") from None

    def _complete(self, prompt, response_format):
        kind = request_kind(response_format)
        require(self.expected and self.expected[0] == kind, "Unexpected call order")
        request = payload(prompt, response_format)
        seq = len(self.rows)
        meta = dict(seq=seq, block=self.block, step=self.step, kind=kind,
                    signature=self.signature, request_sha256=sha(canonical(request)))
        path = self.folder / "calls" / f"{seq:05d}.json"
        if path.exists():
            saved = read(path)
            require(saved["meta"] == meta, "Request drift on resume")
            raw, usage = saved["completion"], saved["usage"]
            require(sha(canonical((meta, raw, usage))) == saved["checksum"], "Cache drift")
            self.loaded += 1
        else:
            raw, usage = self._live(request, meta)
            save(path, dict(meta=meta, completion=raw, usage=usage,
                            checksum=sha(canonical((meta, raw, usage)))), compact=True)
        require(type(raw) is str and usage["http"] == 200, "Invalid cache")
        self.stats.update(response_stats(raw, kind))
        self.rows.append(dict(**meta, **usage, completion_sha256=sha(raw.encode())))
        self.expected.pop(0)
        return raw

    def costs(self):
        by_kind = {}
        for kind in ("analyze", "evolve", "keywords"):
            rows = [r for r in self.rows if r["kind"] == kind]
            by_kind[kind] = {
                "n": len(rows), "input_tokens": sum(r["input"] for r in rows),
                "output_tokens": sum(r["output"] for r in rows),
                "length_stops": sum(r.get("stop") == "length" for r in rows),
                "request_seconds": round(sum(r["ms"] for r in rows) / 1000, 3),
            }
        return by_kind

    def progress(self):
        return dict(at=stamp(), calls=len(self.rows), cached=self.loaded, block=self.block, step=self.step,
                    stats=dict(self.stats), costs=self.costs(), errors=self.errors)
