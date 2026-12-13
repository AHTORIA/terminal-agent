"""PersonaMem-v2 32k text adapter. Public model-generated histories, CC BY 4.0.

See PM2_SPLIT.md. Only (query, user_messages) may enter a method. The opaque ID
is for returning a prediction to the evaluator. No URLs inside messages are used.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REVISION = "ed956dea41521fc4499acbc63f966e0fd3c053ba"
HOST = "https://huggingface.co"
NAME = "bowen-upenn/PersonaMem-v2"
BASE = f"{HOST}/datasets/{NAME}/resolve/{REVISION}/"
TREE = f"{HOST}/api/datasets/{NAME}/tree/{REVISION}/data/chat_history_32k?limit=1000"
CSV_SHA = "95f2a8a324aab7baf2af937feae12731369e2abf7cad5ab3e170594cb25a3e52"
LIST_SHA = "8a06c0c7cbd00cce281591548eb02275e0ef050b729b0f78bb18f6651bd77395"
SPLIT_SHA = {
    "dev": "e72aa2e9b722d1aafdde7da691afa2b40371a4615b8b3d7b1e057a4b6c627edb",
    "holdout": "56f3925185fff16692449c330d3baff92884496d234f77a867f0c73a362a2833",
}


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def person_id(code):
    return sha("pm2/persona/v1/" + code)


def item_id(index):
    return sha(f"pm2/query/v1/{index}")[:20]


def file_sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _streaming(src)


def _streaming(stream):
    result = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 128), b""):
        result.update(chunk)
    return result.hexdigest()


def membership(root, split="dev", *, unlock=False):
    require(split in SPLIT_SHA and (split == "dev" or unlock),
            "Held-out identities are sealed. Freeze methods and scoring before explicit release.")
    source = root / "v2.csv"
    require(file_sha(source) == CSV_SHA, "Wrong task snapshot")
    with source.open(encoding="utf8", newline="") as src:
        ids = sorted({row["persona_id"] for row in csv.DictReader(src)}, key=person_id)
    require(len(ids) == 200, "Unexpected persona count")
    dev, test = ids[:50], ids[50:]
    for name, group in (("dev", dev), ("holdout", test)):
        require(sha("\n".join(group) + "\n") == SPLIT_SHA[name], "Invalid membership")
    return set(dev if split == "dev" else test)


def _rows(root, split, unlock):
    access = membership(root, split, unlock=unlock)
    with (root / "v2.csv").open(encoding="utf8", newline="") as src:
        for i, row in enumerate(csv.DictReader(src)):
            if row["persona_id"] in access:
                yield item_id(i), row


def _read_url(url, limit):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=75) as response:
                require(response.url.startswith("https://"), "Insecure redirect")
                result = response.read(limit + 1)
            require(len(result) <= limit, "Upstream file exceeds verified size limit")
            return result
        except (TimeoutError, OSError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(value)


def _manifest(root, download=False):
    path = root / "pm2_tree_complete.json"
    if download and not path.exists():
        entries = {}
        url = TREE
        for _ in range(3):
            require(urllib.parse.unquote(url.split("?")[0]) == TREE.split("?")[0], "Unexpected tree page")
            with urllib.request.urlopen(url, timeout=60) as response:
                page = json.loads(response.read(1_000_000))
                more = re.search(r'<([^>]+)>; rel="next"', response.headers.get("Link", ""))
            entries.update({row["path"]: row["oid"] for row in page})
            if not more:
                break
            url = more.group(1)
        payload = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
        require(hashlib.sha256(payload).hexdigest() == LIST_SHA, "Upstream tree mismatch")
        _write(path, payload)
    require(file_sha(path) == LIST_SHA, "Tree changed")
    return json.loads(path.read_text(encoding="utf8"))


def _history(root, link, persona, manifest, download=False):
    pattern = r"data/chat_history_32k/chat_history_\d+_\d+_persona" + re.escape(persona) + r"\.json"
    require(re.fullmatch(pattern, link) and link in manifest, "Bad history link or persona")
    target = root / "pm2-32k" / (person_id(persona) + ".json")
    missing = not target.exists()
    raw = _read_url(BASE + link, 220_000) if missing and download else target.read_bytes()
    check = hashlib.sha1(("blob %d\0" % len(raw)).encode() + raw).hexdigest()
    require(check == manifest[link], "Wrong official history blob")
    obj = json.loads(raw)
    messages = obj["chat_history"]
    require(isinstance(messages, list) and messages, "Empty thread")
    require(str(obj["metadata"]["persona_id"]) == persona and
            obj["metadata"]["total_messages"] == len(messages), "Bad persona link or truncated thread")
    if missing:
        _write(target, raw)
    return messages


def download_data(root, split="dev", *, unlock=False):
    require(split == "dev" or (split == "holdout" and unlock), "Explicit release required")
    root = Path(root)
    table = root / "v2.csv"
    if not table.exists():
        payload = _read_url(BASE + "benchmark/text/benchmark.csv", 42_426_457)
        require(hashlib.sha256(payload).hexdigest() == CSV_SHA, "Wrong CSV snapshot")
        _write(table, payload)
    links = {}
    for _, row in _rows(root, split, unlock):
        code = row["persona_id"]
        source = row["chat_history_32k_link"]
        require(links.setdefault(code, source) == source, "Different links for one person")
    manifest = _manifest(root, True)

    def fetch(code):
        return len(_history(root, links[code], code, manifest, download=True))

    with ThreadPoolExecutor(max_workers=2) as pool:
        for n, _ in enumerate(pool.map(fetch, sorted(links, key=person_id)), 1):
            if n % 10 == 0:
                print(n, "of", len(links), "official histories verified", flush=True)


def iter_public(root, split="dev", *, unlock=False):
    """Yield (opaque_item_id, user_query, tuple_of_all_user_text_in_order).

    Methods receive only the last two fields. Do not pass item IDs or metadata.
    All questions are separate probes after the history and never enter it.
    """
    root = Path(root)
    manifest = _manifest(root)
    seen = set()
    histories = {}
    for key, row in _rows(root, split, unlock):
        code = row["persona_id"]
        if code not in histories:
            raw = _history(root, row["chat_history_32k_link"], code, manifest)
            require(all(m["role"] in ("user", "assistant", "system") and isinstance(m["content"], str)
                        for m in raw), "Unknown message type")
            histories[code] = tuple(m["content"] for m in raw if m["role"] == "user")
        query = ast.literal_eval(row["user_query"])
        require(isinstance(query, dict) and query.get("role") == "user" and
                isinstance(query.get("content"), str) and query["content"].strip(), "Bad user question")
        require(key not in seen and histories[code], "Empty or duplicate probe")
        seen.add(key)
        yield key, query["content"], histories[code]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=sorted(SPLIT_SHA), default="dev")
    parser.add_argument("--release-holdout", action="store_true")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download:
        download_data(args.data, args.split, unlock=args.release_holdout)
    queries = 0
    sizes = []
    for _, q, h in iter_public(args.data, args.split, unlock=args.release_holdout):
        queries += 1
        sizes.append(len(h))
    print(args.split, queries, "questions. User message counts", min(sizes), "to", max(sizes))
