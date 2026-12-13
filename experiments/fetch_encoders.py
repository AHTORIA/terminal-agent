"""Fetch and verify pinned ONNX research dependencies, never import remote code."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
import urllib.request

MODELS = json.loads(Path(__file__).with_name("encoders.json").read_text(encoding="utf-8"))


def verify(path: Path, entry: dict) -> bool:
    if not path.is_file() or path.stat().st_size != entry["bytes"]:
        return False
    digest = hashlib.sha256() if entry["sha256"] else hashlib.sha1(f"blob {entry['bytes']}\0".encode())
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == (entry["sha256"] or entry["git"])


def fetch(folder: Path, name: str, offline: bool = False) -> None:
    item = MODELS[name]
    for file, entry in item["files"].items():
        dest = folder / name / file
        if verify(dest, entry):
            continue
        if offline or dest.exists():
            raise ValueError(f"Missing or unexpected file {dest}. Check the manifest and choose an empty destination.")
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{item['project']}/resolve/{item['revision']}/{file}"
        for attempt in range(3):
            with NamedTemporaryFile(dir=dest.parent, delete=False) as handle:
                temp = Path(handle.name)
            try:
                with urllib.request.urlopen(url, timeout=70) as response, temp.open("wb") as output:
                    if not response.url.startswith("https://"):
                        raise ValueError("Expected HTTPS")
                    for chunk in iter(lambda: response.read(1024 * 1024), b""):
                        output.write(chunk)
                        if output.tell() > entry["bytes"]:
                            raise ValueError("Unexpected size")
                if not verify(temp, entry):
                    raise ValueError(f"Unexpected hash for {name} {file}")
                temp.replace(dest)
                break
            except (OSError, ValueError) as exc:
                if attempt == 2:
                    raise RuntimeError(f"{name} {file}: {type(exc).__name__}") from None
                time.sleep(2**attempt)
            finally:
                temp.unlink(missing_ok=True)
    print(f"{name} verified at {item['revision']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("models", nargs="+", choices=sorted(MODELS))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    for model in args.models:
        fetch(args.folder, model, args.offline)
