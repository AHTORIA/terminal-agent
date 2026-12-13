"""ES-MemEval public synthetic-dialogue probe. No code or source transcripts are extracted.

Chen et al., WWW 2026. Zenodo 18338564, CC BY 4.0. See SPLIT.md.
The decision function receives (query, history, dates). Keys are evaluation metadata.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import tempfile
import urllib.request
import zipfile
from collections import Counter
from datetime import date
from pathlib import Path

RELEASE = "692624208acc077b8867698c1d6fcd998dee641a"
URL = "https://zenodo.org/api/records/18338564/files/slptongji/ES-MemEval-v1.0.0.zip/content"
ARCHIVE_SHA = "9138b190e0468fa32a44982f6aeb880d78f8091d1ef1859c645679de819a52f4"
SOURCE_SHA = "f30698e87fddaeff51270a666c654da604f487a3456ec60d2b6ae08a6fecd420"
SPLITS = {"dev": "3cf14166dfab69d25f418df94cbca1b8d4a4193862b7493e691a889711f0e03a",
          "holdout": "a890baaa14da4ea06c5e139a1ab4f87f00b0c7b4918e95a4779f053ed9095ae4"}
TYPES = {"information extraction", "user modeling", "temporal reasoning", "conflict detection", "abstention"}


def require(test, note):
    if not test:
        raise ValueError(note)


def sha(data):
    return hashlib.sha256(data.encode("utf8") if isinstance(data, str) else data).hexdigest()


def compact(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def write_once(path, obj):
    """Atomic publication without overwriting existing files."""
    blob = (compact(obj) + "\n").encode()
    if path.is_file():
        require(path.read_bytes() == blob, "Conflicting file. Use a new, isolated cache.")
        return sha(blob)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        location = Path(f.name)
        f.write(blob)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(location, path)
    finally:
        location.unlink(missing_ok=True)
    return sha(blob)


def gate(split, unlock):
    require(split in SPLITS and (split == "dev" or unlock), "Holdout remains sealed. See SPLIT.md.")


def generated(pid, ref):
    return bool(re.fullmatch(re.escape(pid) + r"_conv_\d+", ref))


def partition(raw, split, *, unlock=False):
    gate(split, unlock)
    require(len(raw) == len({r["id"] for r in raw}) == 18, "Expected 18 distinct virtual people")
    sizes = []
    for person in raw:
        pid = person["id"]
        require(re.fullmatch(r"p\d+", pid), "Invalid virtual identifier")
        refs = [d["id"] for d in person["dialog_history"]]
        require(all(generated(pid, r) or re.fullmatch(r"esc\d+", r) for r in refs),
                "Unknown conversation origin")
        sizes.append((sum(generated(pid, r) for r in refs), pid))
    require(sum(n for n, _ in sizes) == 316, "Generated counts changed")
    sizes.sort(key=lambda t: (t[0], sha("emsem/person/v1/" + t[1])))
    groups = {k: [] for k in SPLITS}
    for start in range(0, len(sizes), 3):
        triad = sorted((pid for _, pid in sizes[start:start + 3]), key=lambda p: sha("emsem/draw/v1/" + p))
        groups["dev"].extend(triad[:1])
        groups["holdout"].extend(triad[1:])
    for key, people in groups.items():
        require(sha("".join(p + "\n" for p in people)) == SPLITS[key], "Changed identity membership")
    return groups[split]


def evidence_indices(refs, allowed, roles):
    unique = sorted(set(refs))
    rejected, indices = Counter(), []
    for ref in unique:
        if ref in allowed:
            indices.append(allowed[ref])
        elif ref in roles:
            rejected["supporter"] += 1
        elif re.match(r"^esc\d+(?::|$)", ref):
            rejected["seed"] += 1
        elif re.fullmatch(r"p\d+_event_\d+", ref):
            rejected["event"] += 1
        elif re.fullmatch(r"p\d+_conv_\d+:\d+", ref):
            rejected["unresolved_turn"] += 1
        else:
            rejected["unrecognized"] += 1
    return {"indices": sorted(indices), "invalid": dict(sorted(rejected.items())),
            "raw_count": len(refs), "unique_count": len(unique)}


def project(person):
    """Make separate query-only and scorer-only records for one permitted subject."""
    pid = person["id"]
    actor = sha("emsem/person/v1/" + pid)[:20]
    events = Counter(e["conv_id"] for e in person["event_experience"])
    generated_only = [d for d in person["dialog_history"] if generated(pid, d["id"])]
    sessions = sorted(generated_only, key=lambda d: d["timestamp"])
    refs = {d["id"] for d in sessions}
    require(len(refs) == len(sessions) and all(events[r] == 1 for r in refs),
            "Ambiguous generated conversation")
    allowed, roles, history, dates = {}, {}, [], []
    for chat in sessions:
        day = chat["timestamp"]
        require(day == date.fromisoformat(day).isoformat(), "Invalid date")
        for message in chat["dialogue"]:
            key = f"{chat['id']}:{message['idx']}"
            role = message["role"]
            require(role in ("supporter", "seeker") and key not in roles, "Unknown role or duplicate turn")
            roles[key] = role
            if role == "seeker":
                require(isinstance(message["content"], str) and message["content"].strip(),
                        "Missing generated user text")
                allowed[key] = len(history)
                history.append(message["content"])
                dates.append(day)
    probes, annotations = {}, {}
    for outer, group in enumerate(person["questions"]):
        if not generated(pid, group["id"]):
            continue
        require(group["id"] in refs, "Simulated question group has no simulated session")
        for inner, item in enumerate(group["questions"]):
            key = sha(f"emsem/query/v1/{pid}/{outer}/{inner}")[:20]
            require(key not in probes and isinstance(item["question"], str) and item["question"].strip(),
                    "Duplicate or missing generated probe")
            probes[key] = item["question"]
            require(item["capability"] in TYPES and isinstance(item["evidence"], list), "Unknown annotation")
            annotations[key] = {"actor": actor, "kind": item["capability"],
                                **evidence_indices(item["evidence"], allowed, roles)}
    require(probes and history, "Empty synthetic slice")
    return {"history": history, "dates": dates, "queries": probes}, annotations, len(sessions)


def download(root, split="dev", *, unlock=False):
    """Fetch the pinned ZIP into memory. Only the selected synthetic projection reaches disk."""
    gate(split, unlock)
    root = Path(root) / split
    with urllib.request.urlopen(URL, timeout=60) as resp:
        require(resp.url.startswith("https://"), "Invalid transport")
        buf = resp.read(797_965)
    require(sha(buf) == ARCHIVE_SHA, "Wrong Zenodo v1.0.0 release")
    with zipfile.ZipFile(io.BytesIO(buf)) as archive:
        member = archive.getinfo("slptongji-ES-MemEval-6926242/data/evo_emo.json")
        require(member.file_size == 4_482_088, "Unexpected dataset length")
        blob = archive.read(member)
    require(sha(blob) == SOURCE_SHA, "Dataset mismatch")
    raw = json.loads(blob)
    people = partition(raw, split, unlock=unlock)
    by_id = {p["id"]: p for p in raw}
    public, labels, sessions = [], {}, 0
    for pid in people:
        block, tags, n = project(by_id[pid])
        require(not set(labels).intersection(tags), "Question ID collision")
        public.append(block)
        labels.update(tags)
        sessions += n
    manifest = {
        "release": RELEASE, "split": split, "membership": SPLITS[split], "source_sha256": SOURCE_SHA,
        "adapter_sha256": sha(Path(__file__).read_text(encoding="utf8")),
        "provenance": "Tiantian Chen et al., 10.5281/zenodo.18338564, CC BY 4.0. Synthetic projection.",
        "people": len(public), "sessions": sessions, "queries": len(labels),
        "turns": sum(len(h["history"]) for h in public),
        "queries_sha256": write_once(root / "queries.json", public),
        "annotations_sha256": write_once(root / "annotations.json", labels),
    }
    write_once(root / "manifest.json", manifest)
    return manifest


def read_cache(root, split, name, *, unlock=False):
    gate(split, unlock)
    require(name in ("queries", "annotations"), "Unknown cache")
    folder = Path(root) / split
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    require(manifest["membership"] == SPLITS[split] and manifest["source_sha256"] == SOURCE_SHA
            and manifest["release"] == RELEASE and manifest["split"] == split, "Wrong source or partition")
    require(manifest["adapter_sha256"] == sha(Path(__file__).read_text(encoding="utf8")),
            "Adapter changed. Use a new cache.")
    blob = (folder / (name + ".json")).read_bytes()
    require(sha(blob) == manifest[name + "_sha256"], "Modified cache")
    return json.loads(blob)


def iter_public(root, split="dev", *, unlock=False):
    """Yield join key, query, ordered user strings, aligned ISO dates. Pass only the last three."""
    seen = set()
    for block in read_cache(root, split, "queries", unlock=unlock):
        history = tuple(block["history"])
        dates = tuple(block["dates"])
        require(len(dates) == len(history) and dates == tuple(sorted(dates)), "Dates out of sequence")
        for key, query in block["queries"].items():
            require(key not in seen, "Duplicate item key")
            seen.add(key)
            yield key, query, history, dates


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--split", choices=sorted(SPLITS), default="dev")
    cli.add_argument("--release-holdout", action="store_true")
    cli.add_argument("--download", action="store_true")
    args = cli.parse_args()
    if args.download:
        print(download(args.data, args.split, unlock=args.release_holdout))
    rows = list(iter_public(args.data, args.split, unlock=args.release_holdout))
    print(args.split, len(rows), "probes", len({x[2] for x in rows}), "distinct histories")
