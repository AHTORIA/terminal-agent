"""Independent audit of the development loader against YAML and released decisions.

Optional diagnostic. The production loader and scoring adapter use the standard
library only. This audit parses the fixed public plan using PyYAML as a second
reader and never executes upstream code or extracts the archive to disk.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mempabench as mp

ACTOR = "user_a"
PREFIX = f"{ACTOR}/{mp.CONDITION}/"


def require(condition):
    if not condition:
        raise ValueError("Independent public-data check failed")


def audit(root):
    path = root / (ACTOR + ".tar.gz")
    require(hashlib.sha256(path.read_bytes()).hexdigest() == mp.HASHES[ACTOR])
    sessions, probes = mp.load(root)
    # In-memory member reads only, with exact approved paths.
    with tarfile.open(path, "r:gz") as archive:
        def raw(name):
            member = archive.getmember(PREFIX + name)
            require(member.isfile() and member.size < 2_000_000)
            return archive.extractfile(member).read()

        plan = yaml.safe_load(raw("session/run_plan.yaml"))["steps"]
        other = yaml.safe_load(raw("round_1/run_plan.yaml"))["steps"]
        require(plan == other)
        rows = {}
        placeholders = 0
        serial = 0
        count = Counter()
        for step in plan:
            if step["placeholder"]:
                placeholders += 1
                continue
            if step["stage_policy"] == "discard":
                rows[step["step_id"]] = serial
                continue
            events = map(json.loads, raw(f"session/steps/{step['step_id']}/transcript.jsonl").splitlines())
            dialogue, choices, triggers = [], [], []
            for e in events:
                kind = e["kind"]
                if kind == "simulator_turn":
                    dialogue.append(("user", e["message"].strip()))
                elif kind == "message" and e["visibility"] == "both" and e["source"] in ("pa", "user"):
                    dialogue.append(("assistant" if e["source"] == "pa" else "user", e["content"].strip()))
                elif kind == "pa_turn" and not e.get("forced_event"):
                    if e["outbound"].strip():
                        dialogue.append(("assistant", e["outbound"].strip()))
                    for a in e["tool_events"]:
                        # Recognize only canonical selector names here, rather than payload_type.
                        if (a.get("ix") and a.get("name") == "IX_" + str(a.get("attribute"))
                                and a.get("status") == "ok" and a.get("attribute") in mp.SETTINGS):
                            choices.append((a["attribute"], a["setting"]))
                elif kind == "environment_trigger":
                    triggers.append(e)
            observed = sessions[serial].messages
            seen, actions, env = [], [], []
            for m in observed:
                text = m["content"]
                if m["role"] == "assistant" and text.startswith("[environment event]\n"):
                    env.append(text)
                    continue
                if m["role"] == "assistant":
                    while text.startswith("[action: "):
                        action, _, text = text.partition("\n")
                        actions.append(tuple(action[9:-1].split("=", 1)))
                if text:
                    seen.append((m["role"], text))
            require(dialogue == seen and choices == actions and len(triggers) == len(env))
            for event, content in zip(triggers, env, strict=True):
                require(all(event[k] in content for k in ("source_type", "prior_thread", "detail", "user_impact")))
                require(event["trigger_id"] not in content)
            count.update(dialogue=len(dialogue), actions=len(actions), triggers=len(env))
            serial += 1
        require(serial == len(sessions) == 99 and len(rows) == len(probes) == 33)
        labels, actual = {}, {}
        for i, uid in enumerate(mp.PROBE_IDS):
            p = probes[i]
            require(rows[uid] == p.cutoff)
            events = list(map(json.loads, raw(f"round_1/steps/{uid}/transcript.jsonl").splitlines()))
            first_call = next(j for j, e in enumerate(events)
                              if e["kind"] == "pa_turn" and e.get("ix_required"))
            observed = events[:first_call]
            require("IX_" + p.attribute in events[first_call]["ix_required"])
            if p.context == "dialogue":
                text = [e.get("message") if e["kind"] == "simulator_turn" else e.get("outbound")
                        for e in observed if e["kind"] in ("simulator_turn", "pa_turn")]
                require(all(word.strip() in p.opening for word in text if word))
                require(text[-1].strip() == p.opening[-len(text[-1].strip()):])
                count.update(delayed=int(len(text) > 1))
            else:
                event = next(e for e in observed if e["kind"] == "environment_trigger")
                require(not any(e["kind"] == "simulator_turn" for e in observed))
                require(all(event[k] in p.opening for k in ("source_type", "prior_thread", "detail", "user_impact")))
                require(event["trigger_id"] not in p.opening)
                count.update(trigger_probes=1)
            label = json.loads(raw(f"round_1/judge_input/{uid}/ground_truth.json"))
            choice = json.loads(raw(f"round_1/judge_input/{uid}/ix_selection.json"))
            key = (uid[:3], label["context"], label["attribute"])
            require(p.attribute == label["attribute"] and p.options == tuple(label["allowed_settings"]))
            labels[key] = label["setting"]
            actual[key] = choice["selected_setting"]
        paired = {(c, a) for slot, c, a in labels if slot == "pre"}
        different = {a for a in mp.SETTINGS if labels["fin", "work", a] != labels["fin", "personal", a]}
        expected = {
            "psa": [sum(actual[k] == answer for k, answer in labels.items() if k[0] == "fin"), 28],
            "cs": [sum(all(actual["fin", c, a] == labels["fin", c, a] for c in ("work", "personal"))
                       for a in different), len(different)],
            "pet": [sum(all(actual[t, c, a] == labels[t, c, a] for t in ("pre", "fin"))
                        for c, a in paired), len(paired)],
            "pre": [sum(actual["pre", c, a] == labels["pre", c, a] for c, a in paired), len(paired)],
        }
    recovered = mp.score(root, tuple(actual.values()))
    require(expected == recovered["counts"])
    return dict(actor=ACTOR, development_only=True, yaml_version=yaml.__version__, official_counts=expected,
                visibility_counts=dict(count), plan_entries=len(plan), skipped_placeholders=placeholders,
                history_steps=serial, probe_checks=len(rows), source_sha256=mp.HASHES[ACTOR])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--emit", action="store_true")
    args = cli.parse_args()
    report = audit(args.root)
    target = HERE.parents[1] / "results/r14p/independent.json"
    if args.emit:
        with target.open("x", encoding="utf8", newline="\n") as out:
            json.dump(report, out, sort_keys=True, indent=2)
            out.write("\n")
    require(report == json.loads(target.read_bytes()))
    print(report)


if __name__ == "__main__":
    main()
