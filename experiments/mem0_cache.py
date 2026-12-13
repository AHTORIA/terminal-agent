"""Pin Qdrant BM25 stopword resources before offline Mem0 evaluation. No credentials required."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import urllib.request

REV = "22b8d2af71a76161e18dd432d2cee0eefa66e412"
BLOBS = {
    "config.json": "9e26dfeeb6e641a33dae4961196235bdb965b21b",
    "arabic.txt": "ee3a26e793f8ab69a44b30332708cc122b258b51",
    "danish.txt": "d3edc6757912e3d83acfa241859c4a1bdb6005ad",
    "dutch.txt": "cafa0324b53763f7efadda5b0f3d0321ffa7ab38",
    "english.txt": "1280aa3b08d64b846272b2d23314377200db36e9",
    "finnish.txt": "47ee200f6781ddfdb31af37e317e1f05d10a04ff",
    "french.txt": "00af58791541ed63f33c98207199f6b32727f571",
    "german.txt": "c2241d0ee7bbc192abe3b56efffb75f29a29e185",
    "greek.txt": "9d08b144659c4ae804bb84a624e1248bb2b90e40",
    "hungarian.txt": "94e9f9a0b07a68aeff30605fc445db71f63be630",
    "italian.txt": "6ee02b51fb1711625c1de28595615cdecba4de7c",
    "norwegian.txt": "9ac1abbb6cba1fb3159caa6d88b25543b9080031",
    "portuguese.txt": "eb53a8fc2544b16d2a849d98e26c6e34bf07bdb0",
    "romanian.txt": "45651c90ec7ea5b26c51ea9a11fddafb00652190",
    "russian.txt": "ecb83d4a7f393b67b054b44e337d683b2ff2d973",
    "spanish.txt": "6a7d50cc633609c8bc2da53c3dac9a015c248b62",
    "swedish.txt": "742bb6263b99fb2ea6e1e3624a65eb2799a1e24c",
    "turkish.txt": "5a48ccce0737bb38cb99cafa1f8d3d0ce34e7488",
}


def ready(folder, *, offline=True):
    base = Path(folder) / "models--qdrant--bm25"
    pointer = base / "refs/main"
    snap = base / "snapshots" / REV
    if not offline:
        pointer.parent.mkdir(parents=True, exist_ok=True)
        snap.mkdir(parents=True, exist_ok=True)

    def fetch(name):
        path = snap / name
        if offline or path.exists():
            value = path.read_bytes()
        else:
            with urllib.request.urlopen(f"https://huggingface.co/Qdrant/bm25/resolve/{REV}/{name}", timeout=60) as f:
                if not f.url.startswith("https://"):
                    raise ValueError("Insecure redirect")
                value = f.read(500000)
        if hashlib.sha1(f"blob {len(value)}\0".encode() + value).hexdigest() != BLOBS[name]:
            raise ValueError(f"Resource mismatch: {name}")
        if not path.exists() and not offline:
            path.write_bytes(value)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, BLOBS))
    if not pointer.exists() and not offline:
        pointer.write_text(REV, encoding="ascii")
    if pointer.read_text(encoding="ascii") != REV:
        raise ValueError("Use a dedicated cache directory")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--offline", action="store_true")
    opts = parser.parse_args()
    ready(opts.folder, offline=opts.offline)
    print("Verified Qdrant/bm25", REV)
