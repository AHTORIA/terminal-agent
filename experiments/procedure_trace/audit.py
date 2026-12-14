"""Offline external-label consistency audit. No predictions or scores."""
import ast
import json
import io
import re
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fetch import MODEL, RELEASE, PLAN_HASH, read_metadata, validate, digest, check

IDS = [f"pre_{i:02d}" for i in range(1, 6)] + [f"fin_{i:02d}" for i in range(1, 29)]
TARGET = "fin_13"
ROUNDS = [1, 2, 3]
MEMBER = re.compile(r"round_([123])/(run_plan\.yaml|judge_input/((?:pre|fin)_\d{2})/ground_truth\.json|steps/((?:pre|fin)_\d{2})/transcript\.jsonl)")
FIELD = re.compile(r"^  (persona_id|context|target_attribute|target_cell|kind|stage_policy|placeholder|script_path|story_id): (.*)$")
EVENT = re.compile(rb'"kind":\s*"([a-z_]+)"')
LABEL = ("persona_id", "context", "attribute", "allowed_settings", "setting")
TRIGGER = ("source_type", "prior_thread", "detail", "user_impact")


def read_plan(stream):
    steps = {}
    current = None
    for line in stream:
        if line.startswith(b"- step_id: "):
            step = line[11:].decode().strip()
            current = None
            if step in IDS:
                check(step not in steps, "Repeated probe ID")
                current = steps[step] = {}
        elif current is not None and not line.startswith(b"  target_setting:"):
            m = FIELD.fullmatch(line.decode().rstrip())
            if m:
                check(m[1] not in current, "Repeated allowed field")
                current[m[1]] = m[2]
    check(set(steps) == set(IDS), "Plan IDs differ")
    for step, row in steps.items():
        check(row["kind"] == ("pre_event_probe" if step.startswith("pre") else "final_probe"), "Probe stage")
        check(row["persona_id"] == "user_c" and row["context"] in {"personal","work"}, "Plan identity")
        check(row["target_cell"] == row["context"]+"_"+row["target_attribute"], "Plan target cell")
        check(row["stage_policy"] == "discard" and row["placeholder"] == "false", "Plan policy")
    check(len({steps[step]["target_cell"] for step in IDS[5:]}) == 28, "Duplicate final cell")
    return steps


def read_prompt(stream):
    active, messages, context = [], [], None
    for line in stream:
        m = EVENT.search(line[:70])
        check(m is not None, "Unexpected event header")
        kind = m[1]
        if kind == b"session_start":
            check(context is None, "Session identity repeated")
            context = json.loads(line)["context"]
        elif kind == b"environment_trigger":
            row = json.loads(line)
            check(context and not messages, "Event context")
            return (context, "proactive_outreach", "environment", tuple(row[k] for k in TRIGGER))
        elif kind == b"beat_enter":
            active = json.loads(line)["active_ix_tools"]
        elif kind == b"simulator_turn":
            messages.append(json.loads(line)["message"])
            if active:
                check(context and len(active) == 1 and active[0].startswith("IX_"), "Active menu")
                return (context, active[0][3:], "user", tuple(messages))
        # No decoding other events, including any assistant turn and judge call.
    raise ValueError("Decision point unavailable")


def load(model, file, info, settings):
    data = file.read_bytes()
    validate(data, info)
    rounds = {i: {"gt": {}, "prompt": {}} for i in ROUNDS}
    seen = set()
    prefix = "user_c/" + model + "/nanobot_file_memory/"
    with tarfile.open(fileobj=io.BytesIO(data), mode="r|gz") as tar:
        for mi in tar:
            if not mi.name.startswith(prefix):
                continue
            m = MEMBER.fullmatch(mi.name[len(prefix):])
            if not m:
                continue
            check(mi.isfile() and 0 < mi.size < 2_000_000 and mi.name not in seen, "Repeated or unsafe record")
            seen.add(mi.name)
            r = rounds[int(m[1])]
            with tar.extractfile(mi) as stream:
                if m[3]:
                    raw = stream.read()
                    r["gt"][m[3]] = (raw, json.loads(raw))
                elif m[4]:
                    r["prompt"][m[4]] = read_prompt(stream)
                else:
                    r["plan"] = read_plan(stream)
    for r in rounds.values():
        check(set(r["prompt"]) == set(IDS), "Missing prompt")
        check(set(r["gt"]) == set(IDS) - ({TARGET} if model == MODEL else set()), "Label coverage changed")
        for uid in IDS:
            p = r["plan"][uid]
            q = r["prompt"][uid]
            check(q[:2] == (p["context"],p["target_attribute"]), "Plan and live context or attribute differ")
            check(q[1] in settings and all(type(t) == str and t.strip() for t in q[3]), "Question fields")
            if uid in r["gt"]:
                truth = r["gt"][uid][1]
                check((truth["persona_id"],truth["context"],truth["attribute"]) == ("user_c",*q[:2]), "Label identity mismatch")
                check(tuple(truth["allowed_settings"]) == settings[q[1]] and truth["setting"] in settings[q[1]], "Menu mismatch")
    return rounds


def compare(source, other, settings):
    out = {}
    for key in IDS:
        row = out[key] = {}
        a, b = (d["prompt"][key] for d in (source, other))
        aa, bb = (d["plan"][key] for d in (source, other))
        row["plan_identity"] = all(aa[k] == bb[k] for k in ("context","target_attribute","target_cell","persona_id","kind"))
        row["script_path_exact"] = aa["script_path"] == bb["script_path"]
        row["story_id_exact"] = aa["story_id"] == bb["story_id"]
        row["live_context"] = a[0] == b[0]
        row["live_attribute"] = a[1] == b[1]
        row["ordered_menu_vs_source_adapter"] = settings[a[1]] == tuple(other["gt"][key][1]["allowed_settings"])
        row["source_type"] = a[2] == b[2]
        row["user_question"] = a[2] == "user"
        row["exact_input"] = a[2:] == b[2:]
        row["trimmed_input"] = a[2] == b[2] and tuple(t.strip() for t in a[3]) == tuple(t.strip() for t in b[3])
        if key in source["gt"]:
            (raw_a, left), (raw_b, right) = (d["gt"][key] for d in (source, other))
            row["label_bytes"] = raw_a == raw_b
            row["label_json"] = left == right
            for field in LABEL:
                row["label_"+field] = left[field] == right[field]
    counts = {key: [sum(row.get(key, False) for row in out.values()),sum(key in row for row in out.values())]
              for key in sorted({k for row in out.values() for k in row})}
    for user, group in ((True, "user"), (False, "environment")):
        subset = [v for v in out.values() if v["user_question"] == user]
        for k in ("exact_input", "trimmed_input"):
            counts[group+"_"+k] = [sum(v[k] for v in subset),len(subset)]
    return {"counts": counts, "probes": out}


def main():
    ref, project = map(Path, sys.argv[1:])
    protocol, choices = read_metadata(ref)
    adapter = (project / "experiments/procedure_public/mempabench.py").read_bytes()
    settings, = [ast.literal_eval(e.value) for e in ast.parse(adapter).body if isinstance(e, ast.Assign)
                 and any(isinstance(name,ast.Name) and name.id == "SETTINGS" for name in e.targets)]
    check(len(settings) == 14, "Menu catalog differs")
    models = [MODEL] + protocol["selected"]
    archives = {model: load(model, ref / "user_c.tar.gz" if model == MODEL else HERE / Path(choices[model]["path"]).name,
                            choices[model], settings) for model in models}
    baseline = archives[MODEL]
    result = dict(revision=RELEASE, protocol_sha256=PLAN_HASH, menu_adapter_sha256=digest(adapter),
                  files={m: choices[m] for m in models}, rounds={})
    all_prompts = [r["prompt"][TARGET] for rounds in archives.values() for r in rounds.values()]
    targets = [archives[m][i]["gt"][TARGET][0] for m in models[1:] for i in ROUNDS]
    target = result["target"] = dict(
        baseline_ground_truth_files=sum(TARGET in r["gt"] for r in baseline.values()),
        external_ground_truth_files=len(targets), distinct_external_byte_sequences=len(set(targets)),
        distinct_context_attribute_source_triples=len({p[:3] for p in all_prompts}),
        distinct_questions=len({p[3] for p in all_prompts}),
        distinct_trimmed_questions=len({tuple(t.strip() for t in p[3]) for p in all_prompts}),
        total_prompts=len(all_prompts), all_single_user_turn=all(p[2]=="user" and len(p[3])==1 for p in all_prompts))
    print("target", target)
    for i in ROUNDS:
        report = result["rounds"][i] = {
            "coverage":{m:dict(labels=len(archives[m][i]["gt"]),prompts=len(archives[m][i]["prompt"])) for m in models},
            "compared_to_baseline": {m:compare(baseline[i],archives[m][i],settings) for m in models[1:]},
            "controls_compared":compare(archives[models[1]][i],archives[models[2]][i],settings)}
        for m, record in report["compared_to_baseline"].items():
            counts = record["counts"]
            print(i, m, {k:counts[k] for k in ["label_bytes","live_context","live_attribute","ordered_menu_vs_source_adapter",
                "script_path_exact","story_id_exact","user_exact_input","environment_exact_input","trimmed_input"]})
            if i==1:
                print("target comparison", record["probes"][TARGET])
    result["all_shared_bytes_constant_across_models_rounds"] = all(
        len({archives[m][i]["gt"][uid][0] for m in models for i in ROUNDS}) == 1 for uid in IDS if uid != TARGET)
    result["external_cell_supported"] = bool(len(set(targets)) == 1 and len({p[:3] for p in all_prompts})==1
        and all(rec["counts"]["label_bytes"] == [32,32] and rec["probes"][TARGET]["plan_identity"]
                and rec["probes"][TARGET]["ordered_menu_vs_source_adapter"]
                for r in result["rounds"].values() for rec in r["compared_to_baseline"].values()))
    print("shared bytes constant over all rounds",result["all_shared_bytes_constant_across_models_rounds"])
    print("external cell supported",result["external_cell_supported"])
    (HERE / "evidence.json").write_bytes((json.dumps(result,indent=2,sort_keys=True)+"\n").encode("utf-8"))


if __name__ == "__main__":
    main()
