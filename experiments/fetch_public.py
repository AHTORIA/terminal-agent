"""Fetch versioned public benchmark files for local, noncommercial research only.

Read research/DATA_SOURCES.md and the original licenses before running. Does not
fetch external links or images in the data. No records are written to Git.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import tempfile
import urllib.request

LME = ("https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/"
       "98d7416c24c778c2fee6e6f3006e7a073259d48f/")
RAW = "https://raw.githubusercontent.com/"
FILES = {
    "locomo": (RAW + "snap-research/locomo/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/data/locomo10.json",
               "git:d95b872480b413d935821fdc3c84f8a8f5f29e73"),
    "oracle": (LME + "longmemeval_oracle.json",
               "821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c"),
    "short": (LME + "longmemeval_s_cleaned.json",
              "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"),
    "medium": (LME + "longmemeval_m_cleaned.json",
               "9d79e5524794a2e6900a3aa9cb7d9152c5a3e8319c9a87c25494ba1eacee495f"),
    "validmem": (RAW + "zhoushuo119-creator/MemFSM/4bf195721890f1a3d4e31a5631838963586cdb08/"
                 "data/validmem/validmem.json",
                 "abb03ef867355f3fc47459b6ce508af05ae4aa2a6b06846c8feae368255558d0"),
}


def verify(path: Path, name: str) -> str:
    reference = FILES[name][1]
    git = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            git.update(block)
            sha.update(block)
    observed = "git:" + git.hexdigest() if reference.startswith("git:") else sha.hexdigest()
    if reference != observed:
        raise ValueError(f"{name}: unexpected dataset digest")
    return sha.hexdigest()


def download(root: Path, name: str, *, offline: bool = False) -> Path:
    url = FILES[name][0]
    path = root / url.split("/")[-1]
    if not path.is_file() and not offline:
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as t:
            scratch = Path(t.name)
        try:
            with urllib.request.urlopen(url, timeout=120) as response, scratch.open("wb") as output:
                if not response.url.startswith("https://"):
                    raise ValueError("Non-HTTPS redirect")
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    output.write(block)
            verify(scratch, name)
            scratch.replace(path)
        finally:
            scratch.unlink(missing_ok=True)
    digest = verify(path, name)
    print(name, path.name, path.stat().st_size, digest, flush=True)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("names", nargs="+", choices=sorted(FILES))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    for asset in args.names:
        download(args.root, asset, offline=args.offline)
