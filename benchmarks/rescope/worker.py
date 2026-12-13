"""R32 worker. This module receives only control messages and single public turns."""
from __future__ import annotations

from datetime import datetime
import importlib.util
import json
from pathlib import Path
import sys

FIELDS = ("active", "base", "timed", "corrected")
VALUES = {"support": ("listen", "advice"), "length": ("short", "long"),
          "care": ("allow", "deny"), "name": None}
INPUT = ("text", "now", "new_session")


def validate(r):
    if type(r) is not dict or set(r) != set(FIELDS) or type(r["corrected"]) is not bool:
        raise ValueError("Invalid prediction schema")
    for field in FIELDS[:3]:
        if type(r[field]) is not dict or not set(r[field]) <= set(VALUES):
            raise ValueError("Unknown mapping")
        for slot, value in r[field].items():
            if field == "timed":
                if type(value) is not dict or set(value) != {"value", "until"}:
                    raise ValueError("Invalid timed state")
                t = value["until"]
                if (type(t) is not str or not t.endswith("+08:00") or
                        datetime.fromisoformat(t).isoformat(timespec="seconds") != t):
                    raise ValueError("Invalid exclusive deadline")
                value = value["value"]
            if type(value) is not str or not value.strip() or (VALUES[slot] and value not in VALUES[slot]):
                raise ValueError("Invalid slot value")
    return r


def serve(adapter):
    path = Path(adapter).resolve(strict=True)
    sys.path[:0] = [str(path.parent), str(Path(__file__).resolve().parents[2])]
    spec = importlib.util.spec_from_file_location("rescope_adapter_" + path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    factory = mod.factory
    current = None
    try:
        for raw in sys.stdin.buffer:
            cmd = json.loads(raw)
            if cmd == {"open": True} and current is None:
                current = factory()
                if not callable(current.step):
                    raise TypeError("Expected a callable step")
                answer = {"ready": True}
            elif cmd == {"close": True} and current is not None:
                old, current = current, None
                if hasattr(old, "close"):
                    old.close()
                answer = {"closed": True}
            elif current is not None and set(cmd) == set(INPUT):
                answer = validate(current.step(**cmd))
            else:
                raise ValueError("Invalid R32 protocol")
            print(json.dumps(answer, ensure_ascii=True, allow_nan=False), flush=True)
    finally:
        if current is not None and hasattr(current, "close"):
            current.close()


if __name__ == "__main__":
    serve(sys.argv[1])
