"""Ephemeral, loopback-only llama.cpp sessions for the paired experiments.

Use only with locally trusted binaries and synthetic or appropriately licensed inputs.
No user configuration or hosted model fallback is read by this module.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def disable_external():
    for key in list(os.environ):
        if key.upper().startswith(("LANGCHAIN_", "LANGSMITH_", "OPENAI_", "ECHO_", "LLAMA_ARG_")):
            os.environ.pop(key)
    os.environ.update(NO_PROXY="127.0.0.1,localhost", LANGCHAIN_TRACING_V2="false", LANGSMITH_TRACING="false")


@contextlib.contextmanager
def serve(server, model, *, seed=1729, ctx=12288, threads=6):
    disable_external()
    if not Path(server).is_file() or not Path(model).is_file():
        raise FileNotFoundError("Expected an existing local executable and model.")
    with socket.socket() as held:
        held.bind(("127.0.0.1", 0))
        port = held.getsockname()[1]
    address = f"http://127.0.0.1:{port}"
    key = secrets.token_hex(32)
    with tempfile.TemporaryDirectory() as scratch:
        keyfile = Path(scratch) / "access"
        keyfile.write_text(key + "\n", encoding="ascii")
        command = [
            str(Path(server).resolve()), "-m", str(Path(model).resolve()),
            "--host", "127.0.0.1", "--port", str(port), "--no-webui", "--no-slots",
            "--api-key-file", str(keyfile), "--alias", "lab-local", "--seed", str(seed),
            "-c", str(ctx), "-np", "1", "-ngl", "99", "-t", str(threads),
            "--no-cache-prompt", "--cache-ram", "0",
        ]
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        with (Path(scratch) / "server.log").open("wb") as log:
            # On Windows the subprocess audit event otherwise reports executable=None.
            # Pin the same absolute executable that appears in the argument list.
            child = subprocess.Popen(command, executable=command[0], cwd=scratch,
                                     stdout=log, stderr=log, creationflags=flags)
            try:
                req = urllib.request.Request(address + "/v1/models", headers={"Authorization": "Bearer " + key})
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                for _ in range(240):
                    if child.poll() is not None:
                        raise RuntimeError(f"Local server exited with status {child.returncode}. Check llama.cpp flags.")
                    try:
                        with opener.open(req, timeout=2) as response:
                            if response.status == 200 and "lab-local" in {d["id"] for d in json.load(response)["data"]}:
                                break
                    except (TimeoutError, urllib.error.URLError):
                        pass
                    time.sleep(0.5)
                else:
                    raise TimeoutError("Model readiness timeout")
                yield address + "/v1", key, child
            finally:
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(15)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()


class RequestMeter:
    """Observe actual requests at the HTTP boundary without logging headers or credentials."""
    def __init__(self):
        self.rows = []
        self.before = 0.0

    def start(self, request):
        if request.url.host != "127.0.0.1":
            raise ValueError("Only loopback requests are allowed")
        self.before = time.perf_counter()
        payload = json.loads(request.content)
        response_format = payload.get("response_format", {})
        self.rows.append({
            "schema": response_format.get("json_schema", {}).get("name", "text"),
            "prompt_digest": hashlib.sha256(json.dumps(payload.get("messages"), ensure_ascii=False,
                                                        separators=(",", ":")).encode()).hexdigest(),
            "http": None,
        })

    def finish(self, response):
        response.read()
        row = self.rows[-1]
        row.update(http=response.status_code, ms=round((time.perf_counter() - self.before) * 1000, 3))
        try:
            body = response.json()
        except ValueError:
            return
        usage = body.get("usage") or {}
        row.update(input=usage.get("prompt_tokens"), output=usage.get("completion_tokens"))
        if body.get("choices"):
            row["stop"] = body["choices"][0].get("finish_reason")

    def client(self):
        import httpx
        return httpx.Client(trust_env=False, timeout=100, event_hooks={"request": [self.start], "response": [self.finish]})
