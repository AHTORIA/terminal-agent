"""Private development audit. Uses simulator-only source and copy metadata.

All results are descriptive. Metadata never enter development.py predictors.
"""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys
from unittest.mock import patch

if __package__:
    from . import development as dev, stream as s
else:
    import development as dev
    import stream as s


def _check_clean_draws():
    """Reconstruct reply presence and sign without using simulator RNG helpers."""
    def token(root, *path):
        payload = bytearray(root)
        for part in path:
            field = ("s" + part if isinstance(part, str) else "i" + str(part)).encode("ascii")
            payload += len(field).to_bytes(2, "big") + field
        return sha256(payload).digest()

    root = bytes.fromhex("70a6937f370f612e31e71c373cf14764b899e4177d8a48a9")
    observations = {uid: days for uid, code, days in s.users("dev") if code == "D01"}
    assert len(observations) == 8
    counts = Counter()
    for index in range(8):
        sub = token(root, "subject", "D01", index)
        uid = "u" + token(sub, "id").hex()[:24]
        for t, (moves, cues, truth) in enumerate(observations[uid]):
            key = token(sub, "day", t)
            sign = Random(int.from_bytes(token(key, "sign"), "big"))
            reply = Random(int.from_bytes(token(key, "reply"), "big"))
            expected = []
            for i, (c, a) in enumerate(moves):
                if reply.random() >= .72:
                    continue
                threshold = 79 if a == truth[c] else 21
                u = sign.random()
                expected.append((u < threshold/100, (i,), None))
                counts.update(total=1, observed=int(u < threshold/100),
                              expected_hundredths=threshold, below_half=int(u < .5))
            assert tuple(expected) == cues
    return counts


def audit():
    reference = json.loads(Path(__file__).with_name("development-summary.json").read_bytes())
    totals = defaultdict(Counter)
    clean = defaultdict(Counter)
    positional = defaultdict(Counter)
    original = s._conversation

    def instrument(cell, key, day, person, mood, truth, strength):
        trace = []
        state = original(cell, key, day, person, mood, truth, strength, trace=trace)
        moves, cues, _ = state
        assert tuple(cue for _, _, cue in trace) == cues
        roots = {}
        values = totals[cell.code]
        for parcel, n_seen, cue in trace:
            i = parcel.origin
            positive, sources, hint = cue
            c, action = moves[i]
            assert i in sources and max(sources) < n_seen
            values.update(
                delivered=1, delayed=int(parcel.due > i),
                ambiguous_hint=int(len(sources) > 1 and hint is not None),
                ambiguous_hint_right=int(len(sources) > 1 and hint == i),
            )
            if parcel.copy:
                values.update(
                    echoes=1, copied_unchanged=int(positive == roots[i]),
                    echo_positive=int(positive), echo_negative=int(not positive),
                )
                continue
            roots[i] = positive
            values.update(initiators=1)
            if cell.code == "D01":
                label = "match" if action == truth[c] else "mismatch"
                clean[label].update(count=1, positive=int(positive))
            elif cell.code == "V03":
                label = "habit" if action == person.habit[c] else "other"
                zone = "early" if i < 2 else "late"
                for bucket in (label, zone + "_" + label):
                    positional[bucket].update(count=1, positive=int(positive))
        return state

    for split in ("dev", "dev-null"):
        raw = sha256()
        with patch.object(s, "_conversation", new=instrument):
            for row in s.users(split):
                raw.update(dev._line(row))
        if raw.hexdigest() != reference[split]["rows_sha256"]:
            raise RuntimeError("instrumentation altered development rows")
        for code, summary in reference[split]["by_scene"].items():
            counts = totals[code]
            assert counts["initiators"] + counts["echoes"] == counts["delivered"]
            assert counts["delivered"] == summary["counts"]["cues"]
    return {"delivered_by_cell": totals, "D01": clean, "V03": positional,
            "D01_replay": _check_clean_draws()}


if __name__ == "__main__":
    if len(sys.argv) != 1 or not __debug__:
        raise SystemExit("No arguments or optimized Python. Development audit only.")
    sys.stdout.buffer.write((json.dumps(audit(), sort_keys=True, indent=2) + "\n").encode("ascii"))
