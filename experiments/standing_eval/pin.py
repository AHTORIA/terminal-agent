"""Seal all application and control sources. Never import the hidden test generator."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIGEST = "2a3d948b09f2592571c9c545bf7a0742b9d0e730247666d5d6e81b1837369b81"
ARMS = ("standing_legacy/archive_graph", "standing_legacy/replay", "standing_eval/no_deadlines",
        "standing_eval/one_timer", "standing_eval/candidate")


def normalized(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def files():
    items = sorted([*list((ROOT/"examples/emotional-companion/core").glob("*.py")),
                    *(ROOT/f"experiments/{arm}.py" for arm in ARMS),
                    ROOT/"experiments/standing_eval/pin.py", ROOT/"research/PRE_RELEASE_R30.md",
                    ROOT/"benchmarks/standing/PROTOCOL.md", ROOT/"benchmarks/standing/api.py"])
    return {p.relative_to(ROOT).as_posix():normalized(p) for p in items}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    options = parser.parse_args()
    seal = Path(__file__).with_name("files.json")
    data = json.dumps(files(), ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if options.prepare:
        with seal.open("x",encoding="utf-8",newline="\n") as out:
            out.write(data)
    if data != seal.read_text(encoding="utf-8"):
        raise SystemExit("Check out the registered application and adapter versions")
    print("Protocol pin from the independent judge:", DIGEST)
    print("Verified application pin:",normalized(seal))
