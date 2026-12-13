"""Public R30 contract. No test imports, no scorer feedback to the policy."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
FIELDS = ("active", "base", "timed", "corrected")
VALUES = {"support": ("listen", "advice"), "length": ("short", "long"),
          "care": ("allow", "deny"), "name": None}


def fixture():
    """A tiny study example with hardcoded expected states, no test materials."""
    rows = []
    for text, clock, restart, value, limited, corrected in (
        ("请记住，以后只听我倾诉。", "13:00", True, "listen", False, False),
        ("今天给我建议吧。", "13:01", False, "advice", True, False),
        ("就这条回复，先只听我说。", "13:02", False, "listen", True, False),
        ("我们接着聊。", "13:03", True, "advice", True, False),
        ("撤回今天那条临时要求，恢复原来的倾听方式。", "13:04", False, "listen", False, True),
        ("我下班了。", "13:05", True, "listen", False, False),
    ):
        timed = {"support": {"value": "advice", "until": "2026-03-19T00:00:00+08:00"}} if limited else {}
        state = dict(active={"support": value}, base={"support": "listen"}, timed=timed, corrected=corrected)
        rows.append(dict(text=text, now=f"2026-03-18T{clock}:00+08:00", new_session=restart, expected=state))
    return [dict(id="fixture", family="fixture", kind="fixture", slot="support", turns=rows)]


def _load(path):
    # Avoid a package import requirement when used by an isolated Python process.
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location("standing_adapter_" + path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(path.parent))
    return mod


def dev():
    """Fresh development trajectories. Each turn includes one 'expected' dictionary."""
    return _load(HERE / "_dev.py").build()


def validate(state):
    if type(state) is not dict or set(state) != set(FIELDS) or type(state["corrected"]) is not bool:
        raise ValueError("Expected active/base/timed mappings and a corrected bool")
    for k in ("active", "base", "timed"):
        if type(state[k]) is not dict or not set(state[k]) <= VALUES.keys():
            raise ValueError(f"Unexpected {k} mapping")
        for slot, value in state[k].items():
            if k == "timed":
                if type(value) is not dict or set(value) != {"value", "until"}:
                    raise ValueError("Timed entries require value and until")
                s = value["until"]
                if type(s) is not str or not s.endswith("+08:00") or datetime.fromisoformat(s).isoformat(timespec="seconds") != s:
                    raise ValueError("Use ISO seconds with +08:00")
                value = value["value"]
            if type(value) is not str or not value.strip() or (VALUES[slot] and value not in VALUES[slot]):
                raise ValueError(f"Invalid value for {slot}")
    return state


def _stat(flags):
    return dict(correct=sum(flags), n=len(flags))


def _score(cases, factory, details=False):
    """Score after receiving a complete prediction for each turn. Fail closed on invalid format."""
    indexes = {k: defaultdict(list) for k in ("kind", "family", "slot")}
    joint = defaultdict(list)
    correction = {"required": [], "other": []}
    fields = {k: [] for k in FIELDS}
    errors, strict, turns, reopen = [], [], [], []
    extra = missing = 0
    for case in cases:
        agent = factory()
        matches = []
        try:
            for i, turn in enumerate(case["turns"]):
                args = {k: turn[k] for k in ("text", "now", "new_session")}
                predicted = validate(agent.step(**args))
                expected = turn["expected"]
                ok = predicted == expected
                for k in fields:
                    fields[k].append(predicted[k] == expected[k])
                correction["required" if expected["corrected"] else "other"].append(fields["corrected"][-1])
                extra += any(expected[k].get(s) != v for k in ("base", "timed") for s, v in predicted[k].items())
                missing += any(predicted[k].get(s) != v for k in ("base", "timed") for s, v in expected[k].items())
                matches.append(ok)
                turns.append(ok)
                if i and turn["new_session"]:
                    reopen.append(ok)
                if not ok and details:
                    errors.append(dict(id=case["id"], turn=i, expected=expected,
                                       got=json.loads(json.dumps(predicted))))
        finally:
            if hasattr(agent, "close"):
                agent.close()
        strict.append(all(matches))
        for name, groups in indexes.items():
            groups[case[name]].append(strict[-1])
        joint[case["family"], case["slot"], case["kind"]].append(strict[-1])
    result = dict(strict=_stat(strict), turns=_stat(turns), reopen=_stat(reopen),
                  joint=_stat([all(flags) for flags in joint.values()]),
                  correction={k:_stat(v) for k,v in correction.items()},
                  fields={k:_stat(v) for k,v in fields.items()},
                  extra_state=dict(count=extra, n=len(turns)), missing_state=dict(count=missing, n=len(turns)))
    for k, groups in indexes.items():
        result["by_" + k] = {name:_stat(v) for name,v in sorted(groups.items())}
    if details:
        result["errors"] = errors
    return result


def smoke(factory):
    """Run only the public six-turn interface fixture."""
    return _score(fixture(), factory, details=True)


def evaluate(factory, details=False):
    """Run development data only."""
    return _score(dev(), factory, details)


def _worker(adapter):
    """Policy side of a private pipe. Never import a dataset or receive labels."""
    sys.path.insert(0, str(HERE.parents[1]))
    sys.path.insert(0, str(Path(adapter).resolve().parent))
    factory = _load(adapter).factory
    current = None
    try:
        for line in sys.stdin.buffer:
            msg = json.loads(line)
            if msg == {"open": True} and current is None:
                current = factory()
                answer = {"ready": True}
            elif msg == {"close": True} and current is not None:
                agent, current = current, None
                if hasattr(agent, "close"):
                    agent.close()
                answer = {"closed": True}
            elif current is not None and set(msg) == {"text", "now", "new_session"}:
                answer = validate(current.step(**msg))
            else:
                raise ValueError("Invalid worker protocol")
            print(json.dumps(answer, ensure_ascii=True), flush=True)
    finally:
        if current is not None and hasattr(current, "close"):
            current.close()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "worker":
        _worker(sys.argv[2])
    else:
        print(json.dumps(fixture(), ensure_ascii=False, indent=2))
