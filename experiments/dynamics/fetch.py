"""Pinned public synthetic benchmarks. Explicit download, no tokens, no remote inference."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import urllib.request

PINS = json.loads(Path(__file__).with_name("pins.json").read_text(encoding="utf8"))


def verify(path, size, expected):
    if not path.is_file() or path.stat().st_size != size:
        return False
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest() == expected


def pinned(root, name, filename, *, download=False, models=None):
    entry = (PINS if models is None else models)[name]
    size, expected = entry["files"][filename]
    path = root / name / filename
    if path.is_file():
        if not verify(path, size, expected):
            raise ValueError(f"Damaged cache {name}/{filename}. Move it aside before re-fetching.")
        return path
    if not download:
        raise FileNotFoundError(f"{name}/{filename} unavailable. Use fetch.py --download.")
    noun = "datasets/" if models is None else ""
    base = f"https://huggingface.co/{noun}{entry['repo']}/resolve/{entry['revision']}/"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    at = tmp.stat().st_size if tmp.is_file() else 0
    if at > size:
        raise ValueError("Excess bytes in partial file")
    if at < size:
        headers = {"Range": f"bytes={at}-"} if at else {}
        try:
            with urllib.request.urlopen(urllib.request.Request(base + filename, headers=headers), timeout=100) as f:
                if not f.geturl().startswith("https://"):
                    raise ValueError("Require encrypted download")
                if f.status == 206:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", f.headers.get("Content-Range", ""))
                    if not match or int(match[1]) != at or int(match[3]) != size:
                        raise ValueError("Unexpected byte range")
                elif f.status == 200:
                    at = 0
                else:
                    raise ValueError("Unexpected response")
                with tmp.open("ab" if at else "wb") as sink:
                    while chunk := f.read(1 << 20):
                        at += len(chunk)
                        if at > size:
                            raise ValueError("Unexpected payload")
                        sink.write(chunk)
        except (OSError, TimeoutError) as ex:
            raise RuntimeError(f"Download {name}/{filename} failed: {type(ex).__name__} "
                               f"status={getattr(ex, 'code', None)}; rerun to resume.") from None
    if not verify(tmp, size, expected):
        raise ValueError("Local bytes disagree with the published SHA-256")
    tmp.rename(path)
    return path


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", required=True, type=Path)
    cli.add_argument("--sets", required=True, choices=list(PINS) + ["sample"], nargs="+")
    cli.add_argument("--download", action="store_true")
    args = cli.parse_args()
    for key in dict.fromkeys(args.sets):
        name = "horizon" if key == "sample" else key
        info = PINS[name]
        print(info["repo"], info["revision"], info["license"], flush=True)
        for filename in info["files"]:
            if filename.startswith("sample/") != (key == "sample"):
                continue
            p = pinned(args.data, name, filename, download=args.download)
            print(filename, p.stat().st_size, "ok", flush=True)
