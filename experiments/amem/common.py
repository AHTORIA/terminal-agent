"""Shared offline contract, path and data checks for AMEM-LOC-2-v1."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib import metadata
from itertools import islice
import json
import os
from pathlib import Path
import sys
import uuid

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parent
CONTRACT_SHA = "74b023dfed238c9a2fc06e869bfa36d768ada66ef4b5225440bb9fda47e5e632"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(value: bytes):
    return hashlib.sha256(value).hexdigest()


def digest(path: Path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def contract():
    raw = (HERE / "contract.json").read_bytes()
    require(sha(raw) == CONTRACT_SHA, "Frozen contract digest mismatch")
    return json.loads(raw)


PLAN = contract()
BACKEND = PLAN["backend"]
BLOCKS = PLAN["dataset"]["blocks"]
EVAL = PLAN["evaluation"]


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def save(path: Path, obj, *, compact=False):
    """Atomic publish. A crash before replace leaves a unique uncommitted diagnostic file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(path.name + "." + uuid.uuid4().hex[:10] + ".part")
    data = canonical(obj) if compact else json.dumps(obj, indent=2, sort_keys=True, allow_nan=False).encode()
    with staging.open("xb") as dst:
        dst.write(data + b"\n")
        dst.flush()
        os.fsync(dst.fileno())
    staging.replace(path)


def read(path: Path):
    return json.loads(path.read_bytes())


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def limit_environment(home: Path | None = None):
    """Child process only. Do not pass a normal user's API, telemetry or proxy settings."""
    if home is not None:
        home = home.resolve()
        require(not home.is_relative_to(ROOT), "Keep transient model data outside the repository")
        home.mkdir(parents=True, exist_ok=True)
        keep = {"SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC", "PROCESSOR_ARCHITECTURE",
                "NUMBER_OF_PROCESSORS", "PATHEXT", "OS", "CUDA_VISIBLE_DEVICES"}
        for name in list(os.environ):
            if name.upper() not in keep:
                os.environ.pop(name, None)
        windows = Path(os.environ.get("SystemRoot", "C:/Windows"))
        os.environ["PATH"] = os.pathsep.join((str(Path(sys.executable).parent),
                                               str(windows / "System32"), str(windows)))
        for key in ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "TEMP", "TMP", "TMPDIR",
                    "XDG_CACHE_HOME", "HF_HOME"):
            os.environ[key] = str(home)
        import tempfile
        tempfile.tempdir = str(home)
    os.environ.update(
        OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
        OMP_NUM_THREADS="2", RAYON_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
        ANONYMIZED_TELEMETRY="False", DO_NOT_TRACK="1", LANGCHAIN_TRACING_V2="false",
        LANGSMITH_TRACING="false", NO_PROXY="127.0.0.1,localhost",
    )
    if str(EXP) not in sys.path:
        sys.path.insert(1, str(EXP))


def guards(allowed_server: Path | None):
    """This Python client needs only in-process computation and one loopback server."""
    def audit(event, args):
        if event in {"socket.connect", "socket.bind", "socket.sendto"}:
            address = args[-1]
            if not isinstance(address, tuple) or address[0] not in {"127.0.0.1", "::1"}:
                raise PermissionError("Network disabled except literal loopback")
        elif event in {"socket.getaddrinfo", "socket.gethostbyname"}:
            if args[0] not in {"127.0.0.1", "::1", "localhost"}:
                raise PermissionError("Remote name resolution disabled")
        elif event == "subprocess.Popen":
            if allowed_server is None or Path(args[0]).resolve() != allowed_server.resolve():
                raise PermissionError("Only the pinned local server may be launched")
        elif event == "os.system":
            raise PermissionError("Shell launch disabled")
    sys.addaudithook(audit)


def verify_sources(source: Path):
    for group, record in PLAN["upstream"].items():
        for name, sha256 in record["files"].items():
            require(digest(source / group / name) == sha256, f"Unexpected upstream artifact {group}/{name}")


def verify_data(data: Path):
    from fetch_public import verify
    require(verify(data, "locomo") == PLAN["dataset"]["sha256"], "Wrong LoCoMo bytes")


def verify_encoder(encoders: Path):
    directory = encoders / BACKEND["encoder"]
    for f, field in (("tokenizer.json", "tokenizer_sha256"), ("onnx/model_quantized.onnx", "encoder_sha256")):
        require(digest(directory / f) == BACKEND[field], "Encoder digest mismatch")
    record = read(EXP / "encoders.json")[BACKEND["encoder"]]
    require(record["revision"] == BACKEND["encoder_revision"], "Encoder revision mismatch")


def source_signature():
    common = ["encoders.py", "encoders.json", "public_data.py", "protocol_metrics.py",
              "ranking.py", "local_endpoint.py", "fetch_public.py", "fetch_encoders.py"]
    names = {str(p.relative_to(EXP)).replace(os.sep, "/"): digest(p)
             for p in [*(EXP / f for f in common), *sorted(HERE.glob("*.py"))]}
    packages = {n: metadata.version(n) for n in ("numpy", "scikit-learn", "onnxruntime",
                                                 "tokenizers", "httpx", "psutil")}
    return dict(contract=CONTRACT_SHA, python=sys.version, packages=packages, sources=names)


def target_groups(path: Path):
    """The only label-bearing interface. Never hand targets to the model or retriever."""
    from public_data import locomo
    verify_data(path)
    for spec, (_, probes, targets) in zip(BLOCKS, islice(locomo(path), len(BLOCKS)), strict=True):
        require(len(targets) == len(probes) == spec["questions"], "Unexpected question count")
        require(all(t.block == spec["id"] for t in targets), "Wrong conversation order")
        eligible = [t for t in targets if not t.abstain and t.evidence]
        require(len(eligible) == spec["eligible"], "Unexpected inclusion count")
        require(sum(t.abstain for t in targets) == spec["adversarial"], "Adversarial count")
        require(sum(not t.abstain and not t.evidence for t in targets) == spec["empty_nonadversarial"],
                "Unexpected missing evidence")
        require(sum(bool(set(t.evidence) - set(t.identifiers)) for t in eligible) == spec["malformed_eligible"],
                "Unexpected malformed evidence")
        require(all(len(t.evidence) == len(set(t.evidence)) for t in eligible), "Duplicate gold")
        yield spec, probes, targets


def inputs(path: Path, parser):
    """Require turn alignment with public_data. Return no QA labels, categories or turn IDs."""
    blocks = []
    verify_data(path)
    raw = read(path)
    for spec, probes, targets in target_groups(path):
        transcript = parser(raw[spec["n"]]["conversation"])
        require(len(transcript.sessions) == spec["sessions"], "Unexpected session count")
        texts, times, identifiers = [], [], []
        for session in transcript.sessions.values():
            for turn in session.turns:
                # Same presentation as the upstream test_advanced.py ingestion loop, including spacing.
                texts.append("Speaker " + turn.speaker + "says : " + turn.text)
                times.append(session.date_time)
                identifiers.append(turn.dia_id)
        require(tuple(identifiers) == targets[0].identifiers and len(identifiers) == spec["turns"],
                "Turn alignment failed")
        require(len(set(identifiers)) == len(texts) and all(texts) and all(times), "Empty or duplicate turn")
        blocks.append((tuple(texts), tuple(times), tuple(q.text for q in probes)))
    return blocks
