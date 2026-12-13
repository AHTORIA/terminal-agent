"""Verify the authors' release in RAM and persist only integer role/strategy sequences."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import random
import secrets
import time
import urllib.error
import urllib.request

REPO = Path(__file__).resolve().parents[2]
REVISION = "32c54c15e7651cd68dfab18eee39f63ff0cc1e82"
URL = f"https://huggingface.co/datasets/thu-coai/esconv/resolve/{REVISION}/"
SOURCES = {
    "train.txt": (4037147, "e0231e45a00bca6505ee103e1e69f32518c1460c"),
    "valid.txt": (865254, "2da2f53c3d23bf45db19185e6c82a24dacc05b4d"),
    "test.txt": (881152, "21600d5123764367aa1445f1b7a1f1949e622b12"),
    "process.py": (1786, "83304956c69d1b445062dcac42c4d9400da14e14"),
    "strategy.json": (219, "80bfaea7735b3ab6f100d91b6933158bf725b626"),
    "ESConv.json": (9017487, "2f7a69eeda505053eac68f9ab26fd728d0f6db31"),
}
NAMES = ("Question", "Restatement or Paraphrasing", "Reflection of feelings", "Self-disclosure",
         "Affirmation and Reassurance", "Providing Suggestions", "Information", "Others")
SPLIT_SIZES = {"train": 910, "valid": 195, "test": 195}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch(name: str, manifest: dict) -> bytes:
    size, expected = SOURCES[name]
    for attempt in range(3):
        try:
            with urllib.request.urlopen(URL + name, timeout=60) as response:
                if not response.url.startswith("https://"):
                    raise ValueError("Unexpected transport scheme")
                blob = response.read(size + 1)
            break
        except (TimeoutError, urllib.error.URLError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)
    digest = hashlib.sha1(f"blob {len(blob)}\0".encode("ascii") + blob).hexdigest()
    if digest != expected or size != len(blob):
        raise ValueError(f"{name} differs from the pinned release")
    manifest["files"][name] = {"bytes": size, "git_blob": digest, "sha256": sha(blob)}
    return blob


def strip(dialogue: dict, original: bool, salt: bytes) -> tuple[list[int], bytes]:
    """A keyed ephemeral equality check audits overlap without exporting any text fingerprint."""
    digest = hashlib.blake2b(key=salt)
    sequence = []
    for turn in dialogue["dialog"]:
        role = turn["speaker"]
        if role == ("seeker" if original else "usr"):
            is_supporter, label = False, -1
        elif role == ("supporter" if original else "sys"):
            strategy = (turn["annotation"] if original else turn)["strategy"]
            if strategy not in NAMES:
                raise ValueError("Unexpected strategy in the versioned source")
            is_supporter, label = True, NAMES.index(strategy)
        else:
            raise ValueError("Unexpected role in the versioned source")
        sequence.append(label)
        # Used only in RAM to check dialogue identity and split integrity.
        sentence = " ".join(turn["content" if original else "text"].split()).encode("utf8")
        digest.update(bytes([is_supporter]) + len(sentence).to_bytes(4, "big") + sentence)
    return sequence, digest.digest()


def encode(rows: list[list[int]]) -> bytes:
    return "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows).encode("ascii")


def audit_source() -> tuple[dict, dict]:
    manifest = {"source": URL, "files": {}, "splits": {}, "seed": 13, "license": "CC-BY-NC-4.0"}
    fetch("process.py", manifest)  # Hash only, never execute code from the dataset.
    if json.loads(fetch("strategy.json", manifest)) != [f"[{s}]" for s in NAMES]:
        raise ValueError("Strategy order changed")
    salt = secrets.token_bytes(32)
    ordered = [strip(row, True, salt) for row in json.loads(fetch("ESConv.json", manifest))]
    if len(ordered) != 1300:
        raise ValueError("Unexpected release size")
    random.Random(13).shuffle(ordered)
    expected = {"valid": ordered[:195], "test": ordered[195:390], "train": ordered[390:]}
    output, identities = {}, {}
    for split, n in SPLIT_SIZES.items():
        rows = [strip(json.loads(row), False, salt) for row in fetch(f"{split}.txt", manifest).splitlines()]
        if rows != expected[split] or len(rows) != n:
            raise ValueError(f"Original-to-reformatted alignment failed: {split}")
        output[split] = [values for values, _ in rows]
        identities[split] = [fingerprint for _, fingerprint in rows]
        support = sum(v >= 0 for row, _ in rows for v in row)
        opening = sum(row[0] >= 0 for row, _ in rows)
        manifest["splits"][split] = {
            "dialogues": n,
            "utterances": sum(len(seq) for seq, _ in rows),
            "supporter_turns": support,
            "unscored_openings": opening, "eligible_turns": support - opening,
            "interior_consecutive_supporters": sum(a >= 0 and b >= 0 for seq, _ in rows
                                                   for a, b in zip(seq, seq[1:])),
            "exact_duplicates_within": n - len(set(identities[split])),
            "structure_sha256": sha(encode(output[split])),
        }
    manifest["cross_split_exact_duplicates"] = {
        f"{a}__{b}": len(set(identities[a]) & set(identities[b]))
        for a, b in itertools.combinations(SPLIT_SIZES, 2)}
    evaluation = set(identities["valid"]) | set(identities["test"])
    manifest["overlap_train_rows"] = [i for i, key in enumerate(identities["train"]) if key in evaluation]
    manifest["seed_13_alignment_verified"] = True
    return output, manifest


def local_path(path: Path) -> Path:
    resolved = path.resolve()
    if resolved.is_relative_to(REPO):
        raise ValueError("Use a scratch directory outside this repository for the local benchmark cache")
    return resolved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    destination = local_path(args.cache)
    if destination.exists() and any(destination.iterdir()):
        parser.error("Choose a new empty destination, or reuse the cache without this step")
    results, manifest = audit_source()
    destination.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, rows in results.items():
        with (destination / f"{name}.jsonl").open("xb") as stream:
            stream.write(encode(rows))
    with (destination / "manifest.json").open("x", encoding="utf8") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
