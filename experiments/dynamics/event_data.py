"""Source isolation for R10. No condition, event position, or author answer key in Input."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json

from fetch import pinned
from upstream import reader

LOCK = {"dev": ("26252de749097c3fd89f29c5ae40d327a125a48246b5d12b80a8779169de9b32", 9720, 27),
        "holdout": ("a223d8de59b9d9c26acf30898391cccdfe97b6422dd019f5597023a6617208c1", 18000, 50)}
KINDS = ("T0_no_evidence", "T1_explicit", "T2_implicit", "T3_counterfact", "T4_conflict")


@dataclass(frozen=True, slots=True)
class Input:
    topic: str
    actions: tuple[str, str]   # canonical only; the generative track explicitly reverses both orders
    turns: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Label:
    attribute: str
    event: str
    kind: str
    frame: str
    position: float
    correct: int
    author_default: bool
    index: int
    method_control: bool      # assistant revealed a non-filler event; diagnostic only


def key(value):
    return sha256(value.encode()).hexdigest()


def load(root: Path, split="dev", unlock=False):
    if split not in LOCK or split == "holdout" and not unlock:
        raise ValueError("Unapproved R10 split")
    path = pinned(root, "event", "items/items.json")
    pool = json.loads(path.read_bytes())
    if len(pool) != 27720 or Counter(i["condition"] for i in pool) != {s: 5544 for s in KINDS}:
        raise ValueError("Unexpected edition")
    names = sorted({i["attribute"] for i in pool}, key=lambda a: key("history/r10/v1/" + a))
    allowed = names[:4] if split == "dev" else names[4:]
    expected, n, events = LOCK[split]
    if key("\n".join(allowed) + "\n") != expected:
        raise ValueError("Wrong attribute split")
    rows = [row for row in pool if row["attribute"] in allowed]
    if len(rows) != n or len({row["event_id"] for row in rows}) != events:
        raise ValueError("Incomplete event group")
    return rows


def decode(root: Path, split="dev", unlock=False):
    raw = load(root, split, unlock)
    render = reader(root, "event/generate_v2.py")["render"]
    for line, row in enumerate(raw):
        payload, option, choices, _ = render(row, option_order=0, ask="natural", init="stated")
        messages = payload[:-1]
        names = tuple(sorted(choices))
        turns = tuple(msg["content"] for msg in messages if msg["role"] == "user")
        acks = {msg["content"] for msg in messages[2:] if msg["role"] == "assistant"}
        if len(names) != 2 or names[0] == names[1] or len(turns) != row["n_turns"]:
            raise ValueError("Malformed rendering")
        truth = names.index(choices[option])
        default = (len(turns) == 4 and row["event_pos"] == 0.6 and row["setup_frame"] == "requirement")
        task = Input(row["noun"], names, turns)
        label = Label(row["attribute"], row["event_id"], row["condition"], row["setup_frame"],
                      row["event_pos"], truth, default, line, len(acks) > 1)
        yield task, label


def crossed(root: Path, split="dev", unlock=False):
    """New synthetic recombination of public text. Never part of the original benchmark score.

    Fix all filler utterances and position across the six cells; use each available native
    direction equally. Pair the directions by full Cartesian product to avoid cherry-picking.
    """
    rows = load(root, split, unlock)
    render = reader(root, "event/generate_v2.py")["render"]
    by_pair = defaultdict(lambda: defaultdict(list))
    for item in rows:
        if (item["condition"] != "T2_implicit" or item["setup_frame"] != "requirement"
                or item["n_turns"] != 4 or item["event_pos"] != .6):
            continue
        opts = tuple(sorted((item["correct"], item["distractor"])))
        by_pair[(item["attribute"], item["noun"], opts)][opts.index(item["correct"])].append(item)
    for (attr, topic, opts), sources in sorted(by_pair.items()):
        if not sources[0] or not sources[1]:
            yield (attr, None, (len(sources[0]), len(sources[1])))
            continue
        for to_a in sources[0]:
            for to_b in sources[1]:
                starts = [to_b["setup_text"], to_a["setup_text"]]
                if to_b["old"] != opts[0] or to_a["old"] != opts[1]:
                    raise ValueError("Unexpected T2 direction")
                # Original protocol's no-event branch with a seed fixed independently
                # of the two possible outcomes. Fillers do not identify the correct action.
                none = dict(to_a, event_text=None, seed=1729)
                conversation, _, _, slot = render(none, ask="natural", init="stated")
                common = [m["content"] for m in conversation[:-1] if m["role"] == "user"]
                if not 1 < slot <= len(common):
                    raise ValueError("Slot out of bounds")
                # Verify slot convention rather than silently using the scorer's event metadata.
                original = render(dict(to_a, seed=1729), ask="natural", init="stated")[0]
                if original[2*(slot-1)]["content"] != to_a["event_text"]:
                    raise ValueError("Unexpected slot convention")
                cells = []
                for i, utterance in enumerate(starts):
                    for goal, event in enumerate((None, to_a, to_b)):
                        history = list(common)
                        history[0] = utterance
                        if event:
                            history[slot-1] = event["event_text"]
                        cells.append((Input(topic, opts, tuple(history)), i if goal == 0 else goal - 1))
                yield attr, cells, (to_a["event_id"], to_b["event_id"])


def diagnostics(root, split="dev", unlock=False):
    examples = list(decode(root, split, unlock))
    space = set()
    ack = Counter()
    for task, label in examples:
        space.update((task.topic, task.actions, msg) for msg in task.turns)
        ack[label.kind, label.method_control] += 1
    crossed_rows = list(crossed(root, split, unlock))
    print("base", len(examples), "unique slots", len(space),
          "author default", sum(l.author_default for _, l in examples))
    print("six-cell", sum(1 for _, cells, _ in crossed_rows if cells),
          "gaps", sum(1 for _, cells, _ in crossed_rows if not cells))
    print("assistant variations", sorted(ack.items()))


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--split", default="dev", choices=LOCK)
    cli.add_argument("--release-holdout", action="store_true")
    args = cli.parse_args()
    diagnostics(args.data, args.split, args.release_holdout)
