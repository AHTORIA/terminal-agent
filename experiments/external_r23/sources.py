"""Fixed development inputs. Network I/O is disabled by default."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import runpy
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_CACHE = ROOT.parents[1] / "work/phase2/r23-ext"
FREEZE = "08a8ed0ec3167d3d4a1d3f434e01ae4361e7fbeab6ca93eb269de18396adf84f"
DISCOVER = "https://huggingface.co/datasets/kixlab/DiscoverLLM-multiturn-preferences/resolve/"
LOCAL_A = "r23-svg-train.parquet"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest(path: Path) -> str:
    return sha(path.read_text(encoding="utf-8").encode())


def contract():
    path = HERE / "freeze.json"
    require(digest(path) == FREEZE, "Contract changed")
    data = json.loads(path.read_text("utf-8"))
    require(digest(HERE / "PROTOCOL.md") == data["protocol_sha256_lf"], "Protocol changed")
    return data


def safe_cache(path: Path) -> Path:
    cache = path.resolve()
    require(not cache.is_relative_to(ROOT) and not path.is_symlink(),
            "Use a dedicated directory outside the repository")
    return cache


def svg(cache: Path, fetch=False):
    spec = contract()["A"]
    root = safe_cache(cache)
    path = root / LOCAL_A
    require(not path.is_symlink(), "Refusing a redirected cache file")
    cached = path.exists()
    if cached:
        with path.open("rb") as f:
            payload = f.read(spec["bytes"] + 1)
    elif fetch:
        link = DISCOVER + spec["release"] + "/" + spec["path"]
        with urlopen(link, timeout=50) as response:
            payload = response.read(spec["bytes"] + 1)
    else:
        raise FileNotFoundError("Missing SVG training file. Use --fetch first.")
    require(len(payload) == spec["bytes"] and sha(payload) == spec["sha256"],
            "Invalid SVG training file. Existing file preserved.")
    if not cached:
        root.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(payload)
    return path


def tutor(cache: Path, fetch=False):
    spec = contract()["B"]
    path = HERE.parent / "feedback_public/dev_source.py"
    require(digest(path) == spec["loader_sha256_lf"], "R18 loader changed")
    # Only this project's hash-locked, dev-only reader executes. No upstream code.
    module = runpy.run_path(str(path))
    require(module["REV"] == spec["release"], "TutorDuel release changed")
    return module["load_dev"](safe_cache(cache), fetch=fetch)
