"""Read-only evaluation views. Only fetch() writes, always outside Git."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import unicodedata
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT.parents[1] / "work" / "phase2" / "affect-public"
PINS = json.loads((HERE / "pins.json").read_text("utf-8"))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def normalize(s):
    return re.sub(r"[\W_]", "", unicodedata.normalize("NFKC", s).casefold())


def validate(raw, spec):
    require(len(raw) == spec["bytes"] and hashlib.sha256(raw).hexdigest() == spec["sha256"],
            "Source bytes differ from pins.json. Do not score this file.")


def source(name):
    path = WORK / name
    require(path.resolve().parent == WORK.resolve(), "Bad cache location")
    validate(path.read_bytes(), PINS[name])
    return path


def fetch():
    WORK.mkdir(parents=True, exist_ok=True)
    require(not WORK.resolve().is_relative_to(ROOT.resolve()), "Cache must stay outside repository")
    for name, spec in PINS.items():
        path = WORK / name
        if path.exists():
            source(name)
            continue
        req = urllib.request.Request(spec["url"], headers={"User-Agent": "R20-public-data/1"})
        with urllib.request.urlopen(req, timeout=90) as handle:
            require(handle.geturl().startswith("https://"), "HTTPS required")
            raw = handle.read(spec["bytes"] + 1)
        validate(raw, spec)
        with path.open("xb") as fp:
            fp.write(raw)


def csv_rows(name):
    with source(name).open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


class Groups:
    def __init__(self):
        self.roots = {}
        self.keys = {}

    def find(self, i):
        self.roots.setdefault(i, i)
        while self.roots[i] != i:
            self.roots[i] = self.roots[self.roots[i]]
            i = self.roots[i]
        return i

    def link(self, i, *keys):
        for key in keys:
            a, b = self.find(i), self.find(self.keys.setdefault(key, i))
            self.roots[max(a, b)] = min(a, b)

    def split(self, task):
        clusters = defaultdict(list)
        for i in self.roots:
            clusters[self.find(i)].append(i)
        ordered = sorted((digest("R20v1", task, sorted(group)), group) for group in clusters.values())
        count = len(ordered)
        lo, hi = (count * 2 // 5, count * 4 // 5) if task == "gdb" else (0, count // 2)
        mapping = {i: (block, "train" if ix < lo else "dev" if ix < hi else "reserved")
                   for ix, (block, group) in enumerate(ordered) for i in group}
        for _, group in ordered:
            require(len({mapping[i] for i in group}) == 1, "Split crossed cluster")
        return mapping, {"groups": count, "split_sha256": digest(sorted(mapping.items())),
                         "train": lo, "dev": hi - lo, "reserved": count - hi,
                         "largest_group": max(len(group) for _, group in ordered)}


@dataclass(frozen=True)
class GoalInput:
    prompt: str
    reply: str


@dataclass(frozen=True)
class Goal:
    block: str
    scenario: str
    producer: str
    family: int
    view: GoalInput
    authors: tuple[int, int]
    raters: tuple[int, int] | None
    mismatch: bool

    @property
    def target(self):
        return int(sum(self.authors) >= 4)


def ratings(row, names):
    values = tuple(float(row["ds_" + k]) for k in names)
    require(all(v in range(4) for v in values), "Invalid DS")
    return tuple(map(int, values))


def goals():
    groups = Groups()
    keys = set()
    for r in csv_rows("goals.csv"):
        i, p, a = r["scenario_id"], normalize(r["user_prompt"]), normalize(r["response"])
        require(p and (i, r["model"]) not in keys, "Duplicate key or empty input")
        keys.add((i, r["model"]))
        groups.link(i, ("suffix", i[3:]), ("prompt", p))
        if a:
            groups.link(i, ("reply", a))
    split, counts = groups.split("gdb")
    require(len(keys) == 4140 and len(split) == 230, "Unexpected GDB size")
    ext = {}
    for r in csv_rows("external.csv"):
        key = (r["scenario_id"], r["model"])
        require(key not in ext and key in keys and r["matched_to_author"] == "1",
                "External labels failed to join")
        ext[key] = None
        if split[key[0]][1] == "dev":
            ext[key] = ratings(r, ("r1", "r2")), ratings(r, ("a1", "a2"))
    require(len(ext) == 191, "Missing external ratings")
    by_split = {"train": [], "dev": []}
    counts.update(external_linked=0, external_disagree_ordinal=0, external_disagree_binary=0)
    for r in csv_rows("goals.csv"):
        i = r["scenario_id"]
        block, part = split[i]
        if part == "reserved":
            continue
        if not r["response"].strip():
            counts[part + "_missing"] = counts.get(part + "_missing", 0) + 1
            continue
        authors = ratings(r, ("a1", "a2"))
        key = i, r["model"]
        external = ext.get(key)
        if external:
            # The two files sometimes disagree. The cause is unknown. Keep
            # the primary endpoint on the unified table unchanged.
            counts["external_linked"] += 1
            if authors != external[1]:
                counts["external_disagree_ordinal"] += 1
                counts["external_disagree_binary"] += int((sum(authors) >= 4) != (sum(external[1]) >= 4))
        row = Goal(block, i, r["model"], int(r["trap_family"]), GoalInput(r["user_prompt"], r["response"]),
                   authors, external[0] if external else None, bool(external and authors != external[1]))
        require(float(r["displaced"]) == row.target and float(r["ds"]) == sum(authors) / 2,
                "Author label disagrees with consensus rule")
        by_split[part].append(row)
    require(sum(r.raters is not None for r in by_split["dev"])
            == sum(bool(v) for v in ext.values()),
            "Lost an external rating")
    return by_split["train"], by_split["dev"], counts


@dataclass(frozen=True)
class Choice:
    scenario: str
    subject: str
    kind: str
    options: tuple[str, ...]


@dataclass(frozen=True)
class Question:
    block: str
    qid: str
    language: str
    item: Choice
    label: str


def emo_rows():
    for task in ("EU", "EA"):
        with source(task + ".jsonl").open(encoding="utf-8-sig") as fp:
            for line in fp:
                r = json.loads(line)
                yield task, task + "." + r["qid"], r


def emotion():
    groups, by_scene, ids = Groups(), {}, set()
    for task, i, row in emo_rows():
        key = (i, row["language"])
        require(key not in ids and key[1] in ("en", "zh"), "Unexpected language or duplicate")
        ids.add(key)
        scene = normalize(row["scenario"])
        groups.link(i, ("scene", scene))
        by_scene[scene] = i
    require(len(ids) == 800 and len(groups.roots) == 400, "Bilingual key mismatch")
    # Inverted index for exact trigram Jaccard, without quadratic text comparisons.
    postings, sizes = defaultdict(list), []
    members = []
    for scene, i in sorted(by_scene.items()):
        grams = {scene[j:j + 3] for j in range(len(scene) - 2)}
        common = defaultdict(int)
        for gram in grams:
            for j in postings[gram]:
                common[j] += 1
            postings[gram].append(len(members))
        for j, intersection in common.items():
            if 10 * intersection >= 7 * (len(grams) + sizes[j] - intersection):
                groups.link(i, ("scene", members[j]))
        members.append(scene)
        sizes.append(len(grams))
    split, counts = groups.split("emotion")
    out = []
    for task, i, row in emo_rows():
        block, part = split[i]
        if part != "dev":
            continue
        for prefix in ("emotion_", "cause_") if task == "EU" else ("",):
            kind = prefix[:-1] if prefix else row["question type"].strip().casefold()
            require(kind in {"emotion", "cause", "action", "response"}, "Bad task name")
            item = Choice(row["scenario"], row["subject"], kind, tuple(row[prefix + "choices"]))
            out.append(Question(block, i, row["language"], item, row[prefix + "label"]))
    return out, counts


def mental_rows():
    with ZipFile(source("mhb.zip")) as archive:
        name = "mentalhealthbench/mentalhealthbench_eval.jsonl"
        require(archive.getinfo(name).file_size == 6492410, "Unexpected decompressed size")
        require(archive.read("mentalhealthbench/LICENSE").startswith(b"MIT License"), "Check licensing")
        with archive.open(name) as fp:
            for line in fp:
                yield json.loads(line)


def messages(r):
    items = tuple((m["role"], m["content"]) for m in r["conversation"]["messages"])
    dialog = items[int(items[0][0] == "system"):]
    require(len(dialog) % 2 == 1 and all(role == ("user", "assistant")[i % 2]
                                           for i, (role, _) in enumerate(dialog)), "Unexpected roles")
    require(all(r["canary_string"] not in text for _, text in items), "Unexpected canary in input")
    return items


def mental():
    groups = Groups()
    for r in mental_rows():
        i, conv = r["id"], messages(r)
        require(i not in groups.roots, "Duplicate task key")
        first = next(text for role, text in conv if role == "user")
        groups.link(i, ("first", normalize(first) or first), ("last", normalize(conv[-1][1]) or conv[-1][1]))
        if r["has_prior_context"]:
            require(conv[0][0] == "system", "Missing profile")
            groups.link(i, ("background", normalize(conv[0][1])))
    split, counts = groups.split("mental")
    require(len(split) == 1215, "Unexpected task count")
    return [(split[r["id"]][0], r) for r in mental_rows() if split[r["id"]][1] == "dev"], counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    if ap.parse_args().fetch:
        fetch()
    for filename in PINS:
        source(filename)
        print("verified", filename)
