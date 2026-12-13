"""Bind the suite registration to a separately pinned public release."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PUBLIC = EXP / "procedure_public"
sys.path.insert(0, str(EXP / "procedure_suite"))
import suite

DATASET = "https://huggingface.co/datasets/mempabench/mempabench-traces"
REVISION = "8512718161b8d7119221ee537a66efcebc15fb7c"
CONDITION = "deepseek_deepseek-v4-flash/nanobot_file_memory"
MANIFEST = "191cd70b1d49b0004551c315ed70b2b021c9935c1baa07608200478e911ba393"
# Compact, sorted UTF-8 JSON of the complete actor -> archive digest mapping.
REGISTRY = "47a00fc73f81b34830d4e053a4f309a09ca7eed4e59def3b33013ec1d59c20a8"
PINS = {
    "selection.json": "7b0485b6f061e924be99cf8a9975bcbca844a59f4a5e5a473fd43a0b170294d9",
    "sources.json": "b6af87be0626adbe6550b019c0302ecfc3bd355a06e0c38b18c5bb228be7ecc6",
    "mempabench.py": "5d54aec93f6047a3f87cbce80b0cf8d7762a06675e248bf58b332781817f7724",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def archive_name(actor):
    require(actor in suite.mp.HASHES, "Actor not in public registry")
    return "traces/" + actor + "/" + CONDITION.replace("/", "__") + ".tar.gz"


def code_hash(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def registration(path, digest):
    """Run before cache access, transfer and completion. No archive opens."""
    require(path.suffix == ".json" and suite.hash_ok(digest) and path.is_file()
            and not path.is_symlink() and path.stat().st_size <= 4_000_000, "Invalid plan reference")
    require(all(code_hash(PUBLIC / name) == h for name, h in PINS.items()), "Public protocol drift")
    mp = suite.mp
    table = json.dumps(mp.HASHES, separators=(",", ":"), sort_keys=True).encode()
    require(Path(mp.__file__).resolve() == PUBLIC / "mempabench.py" and
            (mp.REVISION, mp.CONDITION) == (REVISION, CONDITION)
            and sha256(table).hexdigest() == REGISTRY, "Public adapter drift")
    plan = suite.verified_plan(path, digest)
    actors = plan["actors"]
    require(plan["format"] == "R14P-3" and type(actors) is list and actors
            and all(type(a) is str and a in mp.HASHES for a in actors)
            and len(actors) == len(set(actors))
            and plan["archives"] == {a: mp.HASHES[a] for a in actors},
            "Invalid registered archive set")
    require(all(type(plan[k]) is list for k in ("orders", "seeds", "profiles"))
            and all(type(p["arms"]) is list for p in plan["profiles"]), "Invalid plan array")
    return tuple(actors)


def check_sums(data):
    """Authenticate the bytes, then verify all four pinned rows, even for one actor."""
    require(sha256(data).hexdigest() == MANIFEST, "Unexpected checksum file digest")
    paths = {}
    for line in data.decode("ascii").splitlines():
        row = re.fullmatch(r"([a-f0-9]{64})  ([a-zA-Z0-9_./-]+)", line)
        require(row and row[2] not in paths, "Malformed or repeated checksum row")
        paths[row[2]] = row[1]
    suffix = "/" + CONDITION.replace("/", "__") + ".tar.gz"
    chosen = {name: h for name, h in paths.items() if name.endswith(suffix)}
    require(chosen == {archive_name(a): h for a, h in suite.mp.HASHES.items()},
            "Archive registry differs from public manifest")
