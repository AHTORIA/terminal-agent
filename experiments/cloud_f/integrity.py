"""Durable source provenance. Only reviewed bytes enter the replay tree."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results" / "cloud_f"
SOURCE = HERE / "frozen"
CORE = Path("examples/emotional-companion/core")
TRUSTED = "ca6647ad06915db308f661a86a9506720b71934001be2a4339239bbd0c0bd6c8"
CLOUD_CSV = "0e29b0a36e63b2ab095c8bf75592e7b201ccaa10e54883a2717eec9e74d30c6f"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verified(path, digest):
    require(path.is_file() and not path.is_symlink(), f"Missing or redirected {path.name}")
    raw = path.read_bytes()
    require(sha(raw) == digest, f"Unexpected bytes in {path.name}")
    return raw


def emit(path, data):
    with path.open("xb") as output:
        output.write(data)


def encode(record):
    return (json.dumps(record, ensure_ascii=True, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def provenance():
    manifest = json.loads(verified(HERE / "provenance.json", TRUSTED))
    require(manifest["summary_sha256"] == CLOUD_CSV, "Wrong cloud manifest")
    verified(HERE / "graph" / "graph.patch.txt", manifest["graph_normalized_sha256"])
    verified(HERE / "graph" / "graph_smoke.py.txt", manifest["smoke_sha256"])
    for name, expected in manifest["frozen"].items():
        verified(SOURCE / name, expected)
    return manifest


def locks(folder):
    for name in ("PRE.lock", "POLICY.lock", "SECOND.lock"):
        for line in (folder / name).read_text(encoding="utf8").splitlines():
            digest, file = line.split()
            verified(folder / file, digest)


def prepare(root):
    """The simulation tree contains no app, graph, provider, public dataset or shell launcher."""
    folder = root / "experiments" / "echo_f"
    core = root / CORE
    folder.mkdir(parents=True)
    core.mkdir(parents=True)
    emit(core / "__init__.py", b"")
    for name, expected in provenance()["frozen"].items():
        data = verified(SOURCE / name, expected)
        dest = core if name.startswith("echo_") else folder
        emit(dest / name.removesuffix(".txt"), data)
    locks(folder)
    return folder


def offline(allowed):
    """Defence in depth for reviewed local code. Not an OS security sandbox."""
    for name in list(os.environ):
        if name.upper() not in {"PATH", "SYSTEMROOT", "COMSPEC", "WINDIR", "PATHEXT", "SYSTEMDRIVE"}:
            os.environ.pop(name, None)
    os.environ.update(CUDA_VISIBLE_DEVICES="", LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false",
                      HF_HUB_OFFLINE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")

    def guard(event, args):
        if event in {"socket.connect", "socket.sendto", "socket.getaddrinfo", "socket.gethostbyname",
                     "socket.bind", "subprocess.Popen", "os.system", "os.spawn", "os.posix_spawn"}:
            raise RuntimeError(event)
        writes = (event == "open" and args[2] is not None
                  and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC))
        if (event == "sqlite3.connect" or writes) and not isinstance(args[0], int):
            path = Path(os.fsdecode(args[0])).resolve()
            require(any(path.is_relative_to(base) for base in allowed),
                    "Unexpected write or non-temporary SQLite access")

    sys.addaudithook(guard)
