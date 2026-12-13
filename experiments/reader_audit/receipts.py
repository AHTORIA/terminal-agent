"""A local write-ahead log around the unchanged R08 reader. No model or data imports here."""
from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
from unittest.mock import patch


def require(condition, message):
    if not condition:
        raise ValueError(message)


@contextmanager
def writer(root):
    """Hold an OS lock across both readers. The OS releases the lock on process exit."""
    root.mkdir(exist_ok=True, parents=True)
    with (root / "writer.lock").open("a+b") as f:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class Journal:
    def __init__(self, reader, folder: Path, config, tasks):
        self.r = reader
        self.folder = folder
        self.file = folder / "requests.jsonl"
        self.source = folder / "generation"
        self.config = config
        self.tasks = tasks
        self.chain = reader.digest(config)
        self.pending = None
        self.retries = 0
        self.rows = {}
        if self.file.exists():
            with self.file.open("rb") as f:
                for line in f:
                    require(line.endswith(b"\n"), "Incomplete journal line. Preserve for manual review.")
                    event = json.loads(line)
                    seal = event.pop("seal")
                    require(seal == self.r.digest([self.chain, event]), "Journal or plan mismatch")
                    self.accept(event)
                    self.chain = seal

    def validate(self, row):
        n = len(self.rows)
        self.r.check_part([row], self.tasks[n:n+1])
        call = row["call"]
        require(call["schema"] == "text" and call["stop"] in ("stop", "length"),
                "Invalid response status")
        require(all(type(call[k]) is int for k in ("input", "output", "http")), "Missing integer usage")
        require(all(type(v) in (int, float) and math.isfinite(v) and v >= 0
                    for v in (call["ms"], row["wall_ms"])), "Invalid timing")

    def accept(self, event):
        n = len(self.rows)
        require(n < len(self.tasks) and event["id"] == self.tasks[n][0], "Unexpected request order")
        key = event["id"]
        if self.pending is None:
            require(event == {"id": key, "op": "begin"}, "Missing request start")
            self.pending = key
        elif event == {"id": key, "op": "unresolved"}:
            self.retries += 1
            self.pending = None
        else:
            require(event["op"] == "end" and set(event) == {"id", "op", "row"}, "Missing reply")
            self.validate(event["row"])
            self.rows[key] = event["row"]
            self.pending = None

    def append(self, **event):
        self.accept(event)
        seal = self.r.digest([self.chain, event])
        line = json.dumps(dict(event, seal=seal), ensure_ascii=False, separators=(",", ":"),
                          allow_nan=False).encode() + b"\n"
        with self.file.open("ab") as f:
            require(f.write(line) == len(line), "Short journal write")
            f.flush()
            os.fsync(f.fileno())
        self.chain = seal

    def status(self):
        """Cross-check native part files, tolerating a fully logged but unflushed suffix."""
        done = self.source / "complete.json"
        manifest = self.source / "config.json"
        allowed = {manifest.name, done.name}
        parts = {}
        if self.source.exists():
            if any(self.source.iterdir()) or self.rows or self.pending or self.retries:
                require(self.r.read(manifest)["config"] == self.config, "Reader configuration drift")
            missing = False
            for n in range(0, len(self.tasks), self.r.PART):
                path = self.source / f"part-{n:05d}.json"
                if not path.is_file():
                    missing = True
                    continue
                require(not missing, "Noncontiguous native parts")
                subset = self.tasks[n:n+self.r.PART]
                rows = self.r.read(path)
                require(all(k in self.rows for k, _ in subset)
                        and rows == [self.rows[k] for k, _ in subset], "Part and journal disagree")
                parts[path.name] = self.r.file_sha(path)
                allowed.add(path.name)
            # .writing is a temporary native part. No request can have been sent
            # before the manifest was renamed, and journaled replies survive a crash.
            present = {p.name for p in self.source.iterdir()}
            scratch = {"complete.writing"}
            scratch.add(f"part-{len(parts) * self.r.PART:05d}.writing")
            require(present <= (allowed if done.exists() else allowed | scratch), "Unexpected files")
        else:
            require(not (self.rows or self.pending or self.retries), "Missing native run")
        count = len(self.tasks)
        if done.exists():
            info = self.r.read(done)
            require(len(self.rows) == info["tasks"] == count and info["parts"] == parts
                    and len(parts) == math.ceil(count / self.r.PART), "Bad completion receipt")
        return dict(complete=done.exists(), valid=len(self.rows), remaining=count - len(self.rows),
                    uncertain=self.pending, earlier_unresolved=self.retries, sealed_parts=len(parts),
                    request_ceiling_if_finished=count + self.retries + int(bool(self.pending)),
                    journal=self.chain)

    def run(self, plan, args, retry_id=None):
        state = self.status()
        if state["complete"]:
            require(not retry_id, "Unused retry identifier")
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        require(self.pending == retry_id,
                "Uncertain transmission. Inspect status and explicitly authorize this ID to replay.")
        if self.pending:
            self.append(op="unresolved", id=self.pending)
        original = self.r.send

        def once(url, secret, client, meter, prompt):
            key = self.r.digest(prompt)
            if key not in self.rows:
                if not self.rows:
                    require(self.r.read(self.source / "config.json")["config"] == self.config,
                            "Reader inputs changed between preflight and startup")
                self.append(op="begin", id=key)
                reply = original(url, secret, client, meter, prompt)
                self.append(op="end", id=key, row=dict(id=key, **reply))
            return {k: v for k, v in self.rows[key].items() if k != "id"}

        args.out = self.source
        args.resume = True
        args.smoke = False
        with patch.object(self.r, "send", once):
            self.r.run(plan, self.tasks, args)
        require(self.status()["complete"], "Incomplete run")
