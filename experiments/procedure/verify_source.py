"""Verify an offline copy of LangMem. Print or write PyPI constraints from its own lock file."""
from __future__ import annotations

from argparse import ArgumentParser
from hashlib import sha256
from importlib import metadata, util
from pathlib import Path
import subprocess
import tomllib

COMMIT = "103dbd0c9e11eefd652e792bd4597aece8de2456"
ORIGIN = "https://github.com/langchain-ai/langmem"
VERSION = "0.0.30"


def git(source: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(source), *args])


def tree_digest(root: Path) -> str:
    h = sha256()
    files = sorted(root.rglob("*.py"))
    if not files:
        raise ValueError("Source not found")
    for p in files:
        key = p.relative_to(root).as_posix().encode()
        h.update(key + b"\0" + sha256(p.read_bytes().replace(b"\r\n", b"\n")).digest())
    return h.hexdigest()


def check_source(src: Path):
    if git(src, "rev-parse", "HEAD").decode().strip() != COMMIT:
        raise ValueError("Use the registered upstream commit")
    if git(src, "status", "--porcelain", "--", "src", "pyproject.toml", "uv.lock", "LICENSE"):
        raise ValueError("An upstream file has been edited")
    rows = tomllib.loads((src / "uv.lock").read_text(encoding="utf8"))["package"]
    registry = {p["name"]: p["version"] for p in rows if p["source"].get("registry") == "https://pypi.org/simple"}
    if len(rows) != len({p["name"] for p in rows}):
        raise ValueError("Ambiguous pins, inspect upstream's Python marker conditions first")
    return registry


def installed():
    spec = util.find_spec("langmem")
    if spec is None or spec.origin is None or metadata.version("langmem") != VERSION:
        raise ValueError("Install the registered upstream checkout")
    return tree_digest(Path(spec.origin).parent)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--constraints", type=Path)
    cli.add_argument("--check-install", action="store_true")
    cli.add_argument("--strict", action="store_true")
    args = cli.parse_args()
    pins = check_source(args.root)
    digest = tree_digest(args.root / "src/langmem")
    print("Source", COMMIT, "package", digest)
    if args.constraints:
        with args.constraints.open("x", encoding="ascii", newline="\n") as f:
            for name in sorted(pins):
                f.write(f"{name}=={pins[name]}\n")
    if args.check_install or args.strict:
        if installed() != digest:
            raise ValueError("Installed Python files do not match the locked source")
        drift = {}
        for name, version in pins.items():
            try:
                found = metadata.version(name)
            except metadata.PackageNotFoundError:
                continue
            if found != version:
                drift[name] = [version, found]
        print("Installed version differences with uv.lock", drift)
        if args.strict and drift:
            raise ValueError("Environment differs from upstream")


if __name__ == "__main__":
    main()
