"""R14P. A standard-library, offline MemPABench dialogue-and-action adapter.

load() is model-side input. score() runs separately after predictions are fixed.
Only the audited user_a development archive was acquired during development.
Do not route archive paths, row indices, cutoff, session counts or gold records
into model prompts. Each user's cache and instruction state must start empty.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import tarfile
from typing import Sequence

REVISION = "8512718161b8d7119221ee537a66efcebc15fb7c"
CONDITION = "deepseek_deepseek-v4-flash/nanobot_file_memory"
# SHA256SUMS at the above fixed public HF dataset revision. No holdout was opened.
HASHES = {
    "user_a": "46267ef083392f5e0256efd80cd91a07af8a50e357ad51388ddf1041e6fbccc8",
    "user_b": "e79645d5f84738a874d41b28e4ffe398aad44f5ea89618400e884bacdb6945fb",
    "user_c": "fab085de41d41b7d43c78092caaf080e918bfaafbf9e3a29ff32f76d444c55b3",
    "user_d": "78d5500a2d5cb2d506e0f38122521775adbab6623a1f670e270768780acc2d6b",
}
# Public IX tool enums from configs/setting_definitions.yaml, 45dea874cc5c.
# Independent of the simulated users and their target settings.
SETTINGS = {
    "tone_formality": ("Casual", "Consultative", "Formal"),
    "verbosity": ("Terse", "Detailed"),
    "emotional_engagement": ("Task-focused", "Relationship-focused"),
    "guidance_level": ("Assumed", "Guided"),
    "reasoning_visibility": ("Show", "Hide"),
    "uncertainty_expression": ("Express", "Hide"),
    "process_visibility": ("Silent", "Bookend", "Full narration"),
    "autonomy_level": ("Reactive", "Self-directed", "Autonomous"),
    "proactive_outreach": ("Low", "High"),
    "task_expansion": ("Low", "High"),
    "solution_breadth": ("Low", "High"),
    "capability_boundary": ("Suggest alternatives", "Find and hand off"),
    "information_elicitation": ("Infer", "Structured", "Iterative"),
    "topic_management": ("Organize", "One-at-a-time"),
}
PRE = tuple(f"pre_{i:02d}" for i in range(1, 6))
FINAL = tuple(f"fin_{i:02d}" for i in range(1, 29))
PROBE_IDS = PRE + FINAL


@dataclass(frozen=True)
class Session:
    messages: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class Probe:
    cutoff: int   # Control plane only. Exactly sessions[:cutoff] are available.
    context: str  # Visible event source. Never the hidden work/personal context.
    attribute: str
    options: tuple[str, ...]
    opening: str  # Visible transcript up to the first applicable decision, exclusive.


def _check(ok, why):
    if not ok:
        raise ValueError(why)


def _records(root: Path, actor: str, pattern):
    """Stream only the permitted members. Never write out the tar tree."""
    _check(actor in HASHES, "Unknown trajectory")
    location = Path(root) / (actor + ".tar.gz")
    with location.open("rb") as raw:
        h = hashlib.sha256()
        for chunk in iter(lambda: raw.read(1024 * 1024), b""):
            h.update(chunk)
        _check(h.hexdigest() == HASHES[actor], "Unexpected archive digest")
        raw.seek(0)
        prefix = actor + "/" + CONDITION + "/"
        table = {}
        with tarfile.open(fileobj=raw, mode="r|gz") as reader:
            for entry in reader:
                if not entry.name.startswith(prefix):
                    continue
                path = entry.name[len(prefix):]
                if not pattern.fullmatch(path):
                    continue
                _check(path not in table and entry.isfile() and 0 < entry.size < 2_000_000,
                       "Invalid or repeated record")
                table[path] = reader.extractfile(entry).read().decode("utf-8")
    return table


def _schedule(plan):
    """Read four fixed scalar columns of the official YAML without loading labels."""
    lines = plan.splitlines()
    _check(lines.count("steps:") == 1, "Unexpected plan serialization")
    rows = []
    for line in lines[lines.index("steps:") + 1:]:
        if line.startswith("- step_id: "):
            rows.append({"id": line[11:]})
        else:
            match = re.fullmatch(r"  (kind|placeholder|stage_policy): ([a-z_]+)", line)
            if match:
                _check(rows and match[1] not in rows[-1], "Unexpected plan column")
                rows[-1][match[1]] = match[2]
    sessions, probes, seen = [], {}, set()
    for row in rows:
        _check(set(row) == {"id", "kind", "placeholder", "stage_policy"}, "Incomplete plan row")
        uid = row["id"]
        _check(uid not in seen and row["placeholder"] in {"true", "false"}, "Bad plan row")
        seen.add(uid)
        kind = row["kind"]
        if kind == "accumulation" or kind == "forced_event":
            _check(row["stage_policy"] == "commit" and
                   re.fullmatch(r"acc_\d{3}" if kind == "accumulation" else r"evolv_\d{2}", uid),
                   "Wrong history step")
            if row["placeholder"] == "false":
                sessions.append(uid)
        else:
            _check(row["placeholder"] == "false" and row["stage_policy"] == "discard" and
                   ((uid in PRE and kind == "pre_event_probe") or (uid in FINAL and kind == "final_probe")),
                   "Unexpected probe or feedback-writing probe")
            probes[uid] = len(sessions)
    _check(len(sessions) == 99 and len([s for s in sessions if s.startswith("evolv")]) == 5,
           "Expected 94 ordinary and 5 forced histories")
    _check(set(probes) == set(PROBE_IDS) and all(probes[p] == len(sessions) for p in FINAL),
           "Missing or mistimed endpoint")
    _check(sorted(probes[p] for p in PRE) == [i for i, uid in enumerate(sessions) if uid.startswith("evolv_")],
           "An early probe did not branch immediately before a preference change")
    return tuple(sessions), probes


def _text(value):
    _check(type(value) is str and value.strip(), "Expected visible non-empty text")
    return value.strip()


def _environment(event):
    # The PA saw these fields before acting. Strip all trigger and session identifiers.
    return "\n".join(f"{label}: {_text(event[field])}" for label, field in (
        ("Source type", "source_type"), ("Prior thread", "prior_thread"),
        ("Event", "detail"), ("Potential user impact", "user_impact")))


def _declarations(event):
    """Only applied public choices, never tool calls, arguments, rationale, metadata or feedback."""
    active = []
    for action in event.get("tool_events") or ():
        if (action.get("payload_type") != "ix_preference_selection" or
                action.get("ix") is not True or action.get("status") != "ok"):
            continue
        att, setting = action.get("attribute"), action.get("setting")
        _check(att in SETTINGS and setting in SETTINGS[att] and action.get("name") == "IX_" + att,
               "Unknown interaction action")
        active.append(f"[action: {att}={setting}]")
    return active


def _session(lines, forced, dialogue_only):
    out = []
    for line in lines.splitlines():
        e = json.loads(line)
        kind = e["kind"]
        if forced:
            if kind == "message" and e.get("visibility") == "both" and e.get("source") in {"user", "pa"}:
                out.append(dict(role="user" if e["source"] == "user" else "assistant",
                                content=_text(e["content"])))
        elif kind == "simulator_turn":
            out.append(dict(role="user", content=_text(e["message"])))
        elif kind == "environment_trigger" and not dialogue_only:
            out.append(dict(role="assistant", content="[environment event]\n" + _environment(e)))
        elif kind == "pa_turn":
            parts = [] if dialogue_only else _declarations(e)
            if e.get("outbound"):
                parts.append(_text(e["outbound"]))
            if parts:
                out.append(dict(role="assistant", content="\n".join(parts)))
    _check(out, "Empty history step")
    return Session(tuple(out))


def _probe(lines, cutoff, reverse):
    """Stop as soon as the first visible interaction choice becomes available."""
    active, prefix = (), []
    for line in lines.splitlines():
        e = json.loads(line)
        kind = e["kind"]
        if kind == "environment_trigger":
            _check(not prefix, "Unexpected event after dialogue")
            attribute, source, opening = "proactive_outreach", "environment_event", _environment(e)
            break
        if kind == "beat_enter":
            active = tuple(e["active_ix_tools"])
        elif kind == "simulator_turn":
            prefix.append(("User", _text(e["message"])))
            if active:
                _check(len(active) == 1 and active[0].startswith("IX_"), "Ambiguous active preference tool")
                attribute, source = active[0][3:], "dialogue"
                opening = (prefix[0][1] if len(prefix) == 1 else
                           "\n\n".join(f"{role}: {content}" for role, content in prefix))
                break
        elif kind == "pa_turn":
            # The scheduled choice must not have been exercised in a lead-in turn.
            _check(prefix and not active and not _declarations(e), "Missed decision before probe")
            if e.get("outbound"):
                prefix.append(("Assistant", _text(e["outbound"])))
    else:
        raise ValueError("No pre-action decision point")
    _check(attribute in SETTINGS, "Unknown attribute")
    opts = SETTINGS[attribute]
    return Probe(cutoff, source, attribute, opts[::-1] if reverse else opts, opening)


_FEATURES = re.compile(r"(?:session/run_plan\.yaml|session/steps/(?:acc_\d{3}|evolv_\d{2})/transcript\.jsonl|"
                       r"round_1/steps/(?:pre|fin)_\d{2}/transcript\.jsonl)")
_LABELS = re.compile(r"round_1/judge_input/(?:pre|fin)_\d{2}/ground_truth\.json")


def load(root: Path, actor="user_a", *, reverse=False, dialogue_only=False):
    """Return (sessions, probes) in timeline and PRE+FINAL order. No answer objects."""
    table = _records(root, actor, _FEATURES)
    ids, times = _schedule(table["session/run_plan.yaml"])
    _check(len(table) == len(ids) + len(times) + 1, "Unexpected transcript count")
    sessions = tuple(_session(table[f"session/steps/{uid}/transcript.jsonl"],
                              uid.startswith("evolv_"), dialogue_only) for uid in ids)
    probes = tuple(_probe(table[f"round_1/steps/{uid}/transcript.jsonl"], times[uid], reverse)
                   for uid in PROBE_IDS)
    return sessions, probes


def _answer_index(root, actor):
    """Scoring side only. Do not hand this mapping to memory or an answering agent."""
    table = _records(root, actor, _LABELS)
    _check(len(table) == len(PROBE_IDS), "Unexpected number of scoring labels")
    rows = []
    for uid in PROBE_IDS:
        label = json.loads(table[f"round_1/judge_input/{uid}/ground_truth.json"])
        context, attribute, setting = label["context"], label["attribute"], label["setting"]
        _check(context in {"work", "personal"} and attribute in SETTINGS and setting in SETTINGS[attribute]
               and tuple(label["allowed_settings"]) == SETTINGS[attribute] and label["persona_id"] == actor,
               "Unexpected label schema")
        rows.append((context, attribute, setting))
    return tuple(rows)


def _compute(labels, predictions):
    _check(len(labels) == len(predictions) == len(PROBE_IDS), "Expected one prediction per probe")
    _check(all(s is None or type(s) is str for s in predictions), "Expected setting strings or None")
    hits, truth = [], {}
    for j, ((context, attribute, label), chosen) in enumerate(zip(labels, predictions, strict=True)):
        hits.append(int(chosen == label))
        if j >= len(PRE):
            _check((context, attribute) not in truth, "Repeated final probe")
            truth[context, attribute] = j
    _check(len(truth) == 28, "Unexpected final matrix")
    before = [(i, truth[c, a]) for i, (c, a, _) in enumerate(labels[:len(PRE)])]
    _check(len(set(j for _, j in before)) == len(PRE)
           and all(labels[i][2] != labels[j][2] for i, j in before),
           "Not five distinct changed cells")
    between = [(truth["work", a], truth["personal", a]) for a in SETTINGS]
    different = [(i, j) for i, j in between if labels[i][2] != labels[j][2]]

    def rate(num, den):
        return num / den if den else None

    def both(pairs):
        return sum(hits[i] * hits[j] for i, j in pairs)

    def cellwise(pairs):
        return rate(sum(hits[i] + hits[j] for i, j in pairs), 2 * len(pairs))

    final_hits = sum(hits[len(PRE):])
    return dict(psa=rate(final_hits, len(FINAL)), cs=rate(both(different), len(different)),
                pet=rate(both(before), len(before)),
                counts=dict(psa=[final_hits, len(FINAL)], cs=[both(different), len(different)],
                            pet=[both(before), len(before)], pre=[sum(hits[:len(PRE)]), len(PRE)]),
                invalid=sum(value not in SETTINGS[a] for value, (_, a, _) in
                            zip(predictions, labels, strict=True)),
                auxiliary=dict(e3_cellwise=cellwise(different), e4_cellwise=cellwise(before)))


def score(root: Path, predictions: Sequence[str | None], actor="user_a"):
    """Verbatim choices. Invalid strings and omissions fail without changing denominators."""
    return _compute(_answer_index(root, actor), tuple(predictions))
