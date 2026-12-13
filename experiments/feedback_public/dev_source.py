"""Allowlisted TutorDuel development data only. No Hub repository downloads or user tokens."""
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from urllib.request import urlopen

import numpy as np

REPO = Path(__file__).resolve().parents[2]
REV = "c2a20c70c52c8df6c5dbe462d5ae3e6e08f9fec4"
PREFIX = f"https://huggingface.co/datasets/romainpuech/tutorduel/resolve/{REV}"
QID_HASH = "c5f0a7673892136f4670a260b0e6a830139a3ad7656e154e3a06045c8f73b53d"
HASHES = {
    ("L", "index.json"): "c0bd57e83f3efdbc74c4ab749d6f67a2a0de51e8bdf4d410147feb52eba302df",
    ("J", "index.json"): "43a0984a4f4ca4f9279c469d710ad8f25fe3a48530a5ff8047abf2f16b1a98c4",
    ("L", "qids.npy"): QID_HASH,
    ("J", "qids.npy"): QID_HASH,
    ("L", "P.npy"): "ed337e873d0486d69a1036d01e13ae1e0e5997d6a7057e160755a36f9a0e5043",
    ("J", "P.npy"): "78c3d875414e731ce4e2a4511aa03161a751003b9b376ce0199cf087e10c77dd",
}
MAX_BYTES = 2_100_000


def checked_file(cache: Path, judge: str, filename: str, fetch: bool) -> bytes:
    expected = HASHES[judge, filename]
    root = cache.resolve()
    path = root / f"v3.1{judge}-{filename}"
    if root.is_relative_to(REPO) or path.is_symlink():
        raise ValueError("Use a new external cache directory with regular files.")
    if path.exists():
        with path.open("rb") as f:
            data = f.read(MAX_BYTES)
    elif fetch:
        root.mkdir(parents=True, exist_ok=True)
        with urlopen(f"{PREFIX}/v3.1{judge}/types/dev/{filename}", timeout=40) as f:
            data = f.read(MAX_BYTES)
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Failed to verify download for {path.name}.")
        with path.open("xb") as f:
            f.write(data)
    else:
        raise FileNotFoundError(f"{path.name} missing. Run --fetch first.")
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Invalid digest for {path.name}. Existing file preserved.")
    return data


def validate(index, qids, probabilities):
    if (index["n_arrivals"], index["b"], index["missing_prompts"]) != (300, 24, 0):
        raise ValueError("Unexpected roster or missing judgments")
    names = index["profiles"]
    if len(names) != 300 or not all(re.fullmatch(r"T[0-7]_\w+", n) for n in names):
        raise ValueError("Expected only development template identifiers")
    types = np.array([int(name[1]) for name in names])
    if len(set(names)) != 8 or len(np.unique(types)) != 8 or np.bincount(types).min() < 2:
        raise ValueError("Each of eight templates must occur at least twice")
    if qids.shape != (300, 24) or not np.array_equal(np.sort(qids.ravel()), np.arange(7200)):
        raise ValueError("Question IDs must be unique across arrivals and halves")
    if probabilities.shape != (300, 24, 6, 6):
        raise ValueError("Unexpected choice layout")
    a, b = np.triu_indices(6, 1)
    p = probabilities[..., a, b]
    reverse = probabilities[..., b, a]
    if not (np.all((0 < p) & (p < 1)) and np.allclose(p + reverse, 1, atol=1e-12, rtol=0)):
        raise ValueError("Every off-diagonal pair must have complementary interior probabilities")
    return types


def load_dev(cache: Path, fetch: bool = False):
    indices, ids, tables = {}, {}, {}
    for judge in ("L", "J"):
        indices[judge] = json.loads(checked_file(cache, judge, "index.json", fetch))
        ids[judge], tables[judge] = (
            np.load(io.BytesIO(checked_file(cache, judge, name, fetch)), allow_pickle=False)
            for name in ("qids.npy", "P.npy")
        )
        types = validate(indices[judge], ids[judge], tables[judge])
        tables[judge].setflags(write=False)
    if (indices["J"]["profiles"] != indices["L"]["profiles"]
            or not np.array_equal(ids["L"], ids["J"])):
        raise ValueError("Development judge tables are not aligned")
    return types, tables
