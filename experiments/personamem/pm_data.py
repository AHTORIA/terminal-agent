"""Pinned PersonaMem-v1 32k data adapter. License: MIT, bowen-upenn.

Only the public, simulated 32k release. No personal inputs are loaded. See
PROTOCOL.md for attribution and upstream evaluation references.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


REVISION = "a8076d5608c93ba2a28983cd78aa99b01a163ae7"
SOURCE = "https://huggingface.co/datasets/bowen-upenn/PersonaMem-v1/resolve/" + REVISION + "/"
QUESTIONS = "questions_32k.csv"
CONTEXTS = "shared_contexts_32k.jsonl"
FINGERPRINTS = {
    QUESTIONS: "cccd34cf53e0bc4d9536c04cff5ca045156d9a4e227e83327112482840bbc93c",
    CONTEXTS: "217247ebfec9e8442fc53570c795ab69f21aad08745f7de78d9beab51b122d4a",
}
SEED = 1729
LIMIT = 900
K = 5
METHODS = ("none", "recent", "bm25", "bge", "rrf", "full")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def fingerprint(obj):
    return digest(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())


def download(root):
    root.mkdir(parents=True, exist_ok=True)
    for name, expected in FINGERPRINTS.items():
        path = root / name
        if path.exists():
            require(digest(path.read_bytes()) == expected, "Existing dataset has unexpected checksum")
            continue
        with urllib.request.urlopen(SOURCE + name, timeout=90) as response:
            require(response.url.startswith("https://"), "Unsecured redirect")
            data = response.read(7_000_000)
        require(digest(data) == expected, "Downloaded dataset has unexpected checksum")
        with path.open("xb") as handle:
            handle.write(data)


def clip(s):
    return s if len(s) <= LIMIT else s[:600] + "…" + s[-299:]


@dataclass(frozen=True)
class PublicInput:
    key: str
    thread: str
    stop: int
    question: str
    choices: str


@dataclass(frozen=True)
class Annotation:
    persona: str
    category: str
    gold: str


def visible(history, stop):
    require(0 < stop <= len(history), "Prefix outside the released context")
    return [(idx, message["content"]) for idx, message in enumerate(history[:stop])
            if message["role"] == "user" and message["content"].strip()]


def parse_choices(raw):
    marks = list(re.finditer(r"\(([a-d])\)", raw))
    require([m.group(1) for m in marks] == list("abcd"), "Unexpected options")
    boundaries = [m.start() for m in marks] + [len(raw)]
    options = [raw[m.end():boundaries[i + 1]].strip(" \n\r\t,[]'\"") for i, m in enumerate(marks)]
    require(all(options), "Empty option")
    return options


def load(root, with_labels=False):
    for name, expected in FINGERPRINTS.items():
        require(digest((root / name).read_bytes()) == expected, "Dataset digest mismatch")
    inputs, labels, contexts = {}, {}, {}
    with (root / CONTEXTS).open(encoding="utf8") as src:
        for line in src:
            data = json.loads(line)
            require(len(data) == 1, "Expected one context per line")
            sid, messages = next(iter(data.items()))
            key = fingerprint(["thread", sid])[:16]
            require(key not in contexts and messages, "Repeated or empty thread")
            require(all(m["role"] in {"user", "assistant", "system"} and isinstance(m["content"], str)
                        for m in messages), "Invalid message structure")
            contexts[key] = messages
    with (root / QUESTIONS).open(encoding="utf8", newline="") as handle:
        for row in csv.DictReader(handle):
            code = fingerprint(["item", row["question_id"]])[:16]
            thread = fingerprint(["thread", row["shared_context_id"]])[:16]
            stop = int(row["end_index_in_shared_context"])
            require(code not in inputs and thread in contexts, "Bad question ID or context")
            require(len(visible(contexts[thread], stop)) >= K, "Too few disclosed user messages")
            parse_choices(row["all_options"])
            inputs[code] = PublicInput(code, thread, stop, row["user_question_or_message"], row["all_options"])
            if with_labels:
                gold = row["correct_answer"].lower().strip("() ")
                require(gold in set("abcd"), "Bad gold")
                labels[code] = Annotation(fingerprint(["group", row["persona_id"]])[:16],
                                          row["question_type"], gold)
    require(len(inputs) == 589 and len(contexts) == 37, "Unexpected release")
    if with_labels:
        require(len({label.persona for label in labels.values()}) == 20, "Unexpected persona count")
    return inputs, contexts, labels


def select_keys(root, inputs, per_persona=0):
    """Grouping uses only persona and question IDs. No labels, topics or text."""
    require(per_persona >= 0, "Negative sample size")
    rank = lambda key: digest(f"{SEED}/{key}".encode())
    if not per_persona:
        return sorted(inputs, key=rank)
    groups = defaultdict(list)
    with (root / QUESTIONS).open(newline="", encoding="utf8") as src:
        for row in csv.DictReader(src):
            groups[row["persona_id"]].append(fingerprint(["item", row["question_id"]])[:16])
    require(len(groups) == 20, "Missing persona")
    keys = [k for group in groups.values() for k in sorted(group, key=rank)[:per_persona]]
    require(len(keys) == 20 * per_persona, "Insufficient items for equal-per-persona sampling")
    return sorted(keys, key=rank)


def plan_for(scores, docs):
    require(len(scores) == len(docs), "Scores and docs are misaligned")
    return sorted(docs[j][0] for j in sorted(range(len(scores)),
                                             key=lambda idx: (-scores[idx], -docs[idx][0]))[:K])


def check_plan(inputs, contexts, plan):
    require(plan["revision"] == REVISION and plan["data_sha256"] == FINGERPRINTS, "Wrong release")
    require(plan["k"] == K and plan["clip"] == LIMIT, "Wrong evidence budget")
    require(set(plan["selected"]) == set(inputs), "Wrong set of questions")
    require(fingerprint(plan["selected"]) == plan["selection_sha256"], "Modified retrieval records")
    for key, item in inputs.items():
        pool = dict(visible(contexts[item.thread], item.stop))
        by_method = plan["selected"][key]
        require(set(by_method) == set(METHODS) - {"full"}, "Incomplete retrieval records")
        for method, chosen in by_method.items():
            require(len(chosen) == (0 if method == "none" else K), "Wrong evidence size")
            require(chosen == sorted(set(chosen)) and set(chosen) <= set(pool), "Illegal or future evidence")
            if method == "recent":
                require(chosen == list(pool)[-K:], "Recent window mismatch")


def read_plan(path, inputs, contexts):
    plan = json.loads(path.read_text(encoding="utf8"))
    check_plan(inputs, contexts, plan)
    return plan


def write_new(path, obj, indent=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=indent, separators=(",", ":") if not indent else None)
        handle.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--download", action="store_true")
    args = cli.parse_args()
    if args.download:
        download(args.data)
    examples, histories, _ = load(args.data)
    print("questions", len(examples), "threads", len(histories), "user messages",
          sum(m["role"] == "user" for ctx in histories.values() for m in ctx))
