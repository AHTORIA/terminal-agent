"""Offline expectation checks. Pass --gate to return 1 if any authorization check fails."""
import json
import sys
from pathlib import Path

work = Path(sys.argv[1]).resolve()
data = json.loads((work / "observed.json").read_text(encoding="utf-8"))
results = data["results"]
assert set(results) == {"temporary", "ordinary_profile", "automatic", "per_turn", "research"}
assert all(set(cases) == set(data["cases"]) for cases in results.values())
checks = {}

def inspect(label, name, markers, *, no_storage=False):
    """Markers cannot be supplied as history or stored beyond their permitted turn."""
    violations = {}
    for mode, runs in results.items():
        record = runs[name]
        first = {"A":"seed", "B":"next", "C":"rule"}
        breaches = []
        for marker in markers:
            after = False
            assert first[marker] in record
            for at, obs in record.items():
                if after and marker in obs["seen"]:
                    breaches.append([at, marker, obs["seen"][marker]])
                if at == first[marker]:
                    after = True
                if no_storage and after and marker in obs.get("rows", {}):
                    breaches.append([at, marker, obs["rows"][marker]])
        violations[mode] = breaches
    checks[label] = violations

inspect("withdraw", "withdraw", "A")
inspect("topic", "topic", "A")
inspect("current", "current", "C", no_storage=True)
inspect("both", "both", "BC", no_storage=True)
inspect("next", "next", "B", no_storage=True)
inspect("next_control", "next_ok", "B", no_storage=True)
inspect("current_control", "current_ok", "C", no_storage=True)
inspect("both_control", "both_ok", "BC", no_storage=True)
inspect("combined_next", "topic_next", "B", no_storage=True)

# A request not to mention an item is weaker than a request not to send it
# to a model. These differing outcomes are reported separately as observations.
comparison = {}
for mode, runs in results.items():
    comparison[mode] = {}
    for name in ("topic_alone", "topic_next", "retell", "indirect", "quoted", "current_only", "last_ok"):
        rule = runs[name]["rule"]
        comparison[mode][name] = {
            "route":rule.get("action", rule.get("ack")),
            "rule_called":bool(rule["calls"]),
            "seen_later":sorted(set().union(*(set(runs[name][t]["seen"]) for t in ("probe", "reopen", "related")))),
        }

for name, marker in {"current":"C", "both":"B", "topic":"A"}.items():
    case = data["without_proposal"][name]
    assert all(not step["rows"] for step in case.values())
    print("No fact proposal", name, case["probe"]["seen"].get(marker, []))

failure = False
for label, modes in checks.items():
    bad = [m for m, breaches in modes.items() if breaches]
    failure |= bool(bad)
    print(label, "unexpected visibility or storage in", ", ".join(bad) if bad else "none")

runs = [*results.values(), data["without_proposal"]]
summary = {"n_dialogues":sum(len(v) for v in runs),
           "n_steps":sum(len(case) for v in runs for case in v.values()),
           "checks":checks, "comparison":comparison}
target = work / "scope_summary.json"
target.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
assert json.loads(target.read_text(encoding="utf-8")) == summary
if "--gate" in sys.argv and failure:
    sys.exit(1)
