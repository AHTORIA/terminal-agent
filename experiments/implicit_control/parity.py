"""Deterministic fingerprints for MemRL update/selection under the R14P adapter.

The comparison only covers the declared configuration, memory keys, metadata,
and sorted candidates. Wall timestamps are ignored. No downloads or datasets.
"""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
RAW = "994a27154e78bdfdad07018b795c22c68e26ad30a41c67da7276c75cd85f563b"
BLOCK = "8988d655a83fd2f378c53d1aa6c074a86a75b5adad20835cb83240db1a6b1d9e"
LICENSE = "edb8d2d30665cbc9cf313a6194d6ff6e36fab43a47324ab59fbb3416df77ef55"


class _Reference:
    """Independent tiny in-memory MemOS interface for a supplied MemRL module."""
    def __init__(self, module, menu):
        self.entries = {key: SimpleNamespace(metadata={}, memory=key) for key in menu}
        cube = SimpleNamespace(text_mem=self)
        cfg = module.RLConfig(alpha=.3, gamma=0., epsilon=0., topk=1)
        self.update_q = module.QValueUpdater(SimpleNamespace(mem_cubes={0: cube}),
                                            "synthetic", cfg, default_cube_id=0)
        self.rank = module.ValueAwareSelector(cfg)

    def get(self, key):
        return self.entries[key]

    def update(self, key, record):
        self.entries[key] = SimpleNamespace(**record)

    def observe(self, key, accepted):
        self.update_q.update(key, 1. if accepted else -1.)
        pool = [dict(similarity=1., memory_id=name, metadata=v.metadata)
                for name, v in self.entries.items()]
        selection = self.rank.select(pool, top_k=1)
        order = [(entry["memory_id"], entry["q_estimate"]) for entry in selection["candidates"]]
        if selection["actions"] != [order[0][0]]:
            raise AssertionError("Top-1 selection mismatch")
        return order


def fingerprint(factory):
    """Exercise every nonempty sequence through length four on both menu sizes."""
    out = {}
    for menu in (("a", "b"), ("a", "b", "c")):
        digest = sha256()
        paths = steps = 0
        for n in range(1, 5):
            for events in product(tuple(product(menu, (False, True))), repeat=n):
                obj = factory(menu)
                paths += 1
                trace = []
                for key, accepted in events:
                    scores = obj.observe(key, accepted)
                    entries = obj.entries if isinstance(obj, _Reference) else obj.store.items
                    md = entries[key].metadata
                    trace.append([key, accepted, md["q_visits"], md["last_reward"].hex(),
                                  md["reward_ma"].hex(), md["q_value"].hex(),
                                  [[k, v.hex()] for k, v in scores]])
                    steps += 1
                digest.update((json.dumps(trace, separators=(",", ":"))+"\n").encode("ascii"))
        out[str(len(menu))] = {"paths": paths, "updates": steps, "digest": digest.hexdigest()}
    return out


def check_files(source=None):
    """Compare only exact code lines of an optional official source file. Never run it."""
    code = (ROOT/"upstream/value_driven.py").read_text("utf8")
    body = code[code.index("@dataclass"):].encode("utf8")
    license_text = (ROOT/"upstream/LICENSE").read_text("utf8").encode("utf8")
    if sha256(body).hexdigest() != BLOCK or sha256(license_text).hexdigest() != LICENSE:
        raise ValueError("Vendored algorithm or license differs from the locked version")
    if source is not None:
        raw = Path(source).read_bytes()
        if sha256(raw).hexdigest() != RAW or b"".join(raw.splitlines(keepends=True)[24:220]) != body:
            raise ValueError("Source does not match MemRL c1b322c, lines 25-220")


def verify(policy):
    check_files()
    expected = json.loads((ROOT/"reference.json").read_bytes())
    if expected != fingerprint(policy._Value):
        raise AssertionError("R14P storage or scoring differs from the original MemRL calculation")
    return expected


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT.parent))
    from implicit_control import policy
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-source", type=Path,
                        help="Optional unmodified value_driven.py, checked as data only")
    args = parser.parse_args()
    check_files(args.official_source)
    print(json.dumps(verify(policy), sort_keys=True, indent=2))
