"""Read-only adapters. Model inputs and scoring labels are different Python objects."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

from fetch_public import verify


@dataclass(frozen=True)
class History:
    # No dataset types, gold evidence IDs, source filenames, questions or reference answers.
    texts: tuple[str, ...]
    times: tuple[str, ...]
    sessions: tuple[int, ...]
    speakers: tuple[str, ...]


@dataclass(frozen=True)
class Probe:
    text: str
    instant: str


@dataclass(frozen=True)
class Target:
    key: str
    block: str
    kind: str
    identifiers: tuple[str, ...]
    evidence: tuple[str, ...]
    abstain: bool = False
    response: str = ""
    lure: str = ""


def locomo(path: Path):
    """Official LoCoMo ten conversations, no external images or summaries."""
    verify(path, "locomo")
    rows = json.loads(path.read_text(encoding="utf-8"))
    if len(rows) != 10 or sum(len(r["qa"]) for r in rows) != 1986:
        raise ValueError("Unexpected edition")
    for sample in rows:
        body = sample["conversation"]
        texts, dates, session, people, ids = [], [], [], [], []
        for n in sorted(int(k[8:]) for k in body if re.fullmatch(r"session_\d+", k)):
            for turn in body[f"session_{n}"]:
                ids.append(turn["dia_id"])
                speakers = turn["speaker"]
                item = speakers + ' said, "' + turn["text"] + '"'
                if turn.get("blip_caption"):
                    item += " and shared " + turn["blip_caption"]
                texts.append(item)
                dates.append(body[f"session_{n}_date_time"])
                session.append(n)
                people.append(speakers)
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate turn")
        corpus = History(tuple(texts), tuple(dates), tuple(session), tuple(people))
        probes, targets = [], []
        for index, qa in enumerate(sample["qa"]):
            conv = sample["sample_id"]
            probes.append(Probe(qa["question"], ""))
            targets.append(Target(f"{conv}.{index}", conv, str(qa["category"]), tuple(ids), tuple(qa["evidence"]),
                                  qa["category"] == 5, str(qa.get("answer", "")),
                                  str(qa.get("adversarial_answer", qa.get("answer", "")))))
        yield corpus, probes, targets


def lme_item(row, granularity):
    if granularity not in {"turn", "session"}:
        raise ValueError("Unknown granularity")
    texts, timestamps, periods, identifiers, gold = [], [], [], [], []
    data = zip(row["haystack_sessions"], row["haystack_dates"], row["haystack_session_ids"], strict=True)
    for number, (session, date, original) in enumerate(data):
        users = [(ix, turn) for ix, turn in enumerate(session, 1) if turn["role"] == "user"]
        if granularity == "turn":
            items = [(original + f"_{i}", t["content"], t.get("has_answer", False)) for i, t in users]
        else:
            items = [(original, " ".join(t["content"] for _, t in users),
                      any(t.get("has_answer", False) for _, t in users))]
        for raw_id, content, supported in items:
            ident = raw_id if supported else raw_id.replace("answer", "noans")
            identifiers.append(ident)
            if "answer" in ident:
                gold.append(ident)
            timestamps.append(date)
            periods.append(number)
            texts.append(content)
    key = row["question_id"]
    # Official answer/noans IDs and has_answer are used only in targets.
    corpus = History(tuple(texts), tuple(timestamps), tuple(periods), ("user",) * len(texts))
    probe = Probe(row["question"], row["question_date"])
    target = Target(key, key, row["question_type"], tuple(identifiers), tuple(dict.fromkeys(gold)),
                    "_abs" in key, str(row["answer"]))
    return corpus, [probe], [target]


def longmemeval(path: Path, granularity="session", edition="short"):
    import ijson
    verify(path, edition)
    with path.open("rb") as handle:
        n = 0
        for row in ijson.items(handle, "item"):
            n += 1
            yield lme_item(row, granularity)
    if n != 500:
        raise ValueError("Expected 500 instances")


def groups(name, folder: Path):
    if name == "locomo":
        return locomo(folder / "locomo10.json")
    if name in ("lme-session", "lme-turn"):
        return longmemeval(folder / "longmemeval_s_cleaned.json", name.partition("-")[2])
    raise ValueError(f"Not a free retrieval task: {name}")
