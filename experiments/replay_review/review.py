"""Offline R14 audit. Synthetic HTTP only. Optional verified user_a features, never labels.

Run in the locked LangMem interpreter with -I -B. All effects of patches are local
to this interpreter. No live entry point, credentials, model or server are needed.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager, redirect_stdout
from dataclasses import asdict
from hashlib import sha1, sha256
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
EXP = HERE.parent


def block(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.bind", "subprocess.Popen"}:
        raise RuntimeError(f"Blocked event {event}")


if __name__ != "__main__":
    raise SystemExit("Standalone offline review, run as a script.")

# Only these reviewed files can be loaded from the local Git object database.
# The package, observation adapter, local transport and B5 are supplied by the workspace.
PINS = {
    "6ef0afc": ("9af2cd8ebdb5c597629bf18d7670e2eff39a7758",
                "cf429f6e45523df544d488b10783db7df67b29b8",
                "9fe4f04a38aefcebe2e710f715fb00ec15d07e98"),
    "63abe2b": ("94d32d1c04440c706f1ce03ad43b822134712f32",
                "4d06b89f1a11356774a2726795d88e756284c507",
                "6b9049466a3e2706c9bf73453990d594511397d0"),
    "87bb318": ("94d32d1c04440c706f1ce03ad43b822134712f32",
                "20d93d0223ecd7caacd5c24c8c44066cbfbdedc7",
                "59fe626d810b257ea1771009450c7d2b8c6182a0"),
    "3c28797": ("1a5e206cc2540ca98c9db2b6dd99c6d6c10201d6",
                "72cdc84daf4a94f1df1a4ee0cc8b82d9961bd180",
                "dc7786b574d9e45e67471150e8a0ae1364554d8c"),
}


def local_blob(key):
    environment = dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_TERMINAL_PROMPT="0",
                       GIT_ALLOW_PROTOCOL="file", GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    # Read only the exact source object. No shell, checkout, fetch or target-tree writes.
    data = subprocess.check_output(["git", "--no-replace-objects", "-C", str(EXP.parent),
                                    "cat-file", "blob", key], env=environment)
    if sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != key:
        raise ValueError("Source pin differs")
    return data


cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("--dev-root", type=Path)
cli.add_argument("--profile", choices=("current", *PINS), default="current")
cli.add_argument("--check", action="store_true", help="Compare a pinned run with the recorded audit.")
ARGS = cli.parse_args()
if ARGS.check and ARGS.profile == "current":
    cli.error("Choose a reviewed revision for --check")
sources = {}
if ARGS.profile in PINS:
    for name, key in zip(("interface", "replay", "score"), PINS[ARGS.profile], strict=True):
        sources[name] = local_blob(key)
    sources["native"] = local_blob("af33bbedeacffe1e20e1d62e05cd0361b89cd49f")
    sources["pilot_live"] = local_blob("8598562fc44f0c90a33df56b8be30d8471b1f4e4")
    sources["core.credit"] = local_blob(
        "338970544c26d94a31d1996d87310c814ba58091" if ARGS.profile in {"6ef0afc", "63abe2b"}
        else "81011c3d5b605db68e7e4542fa87f3f32f0a40a0")
    if ARGS.profile == "3c28797":
        sources["first_message"] = local_blob("28e951d9847921a5ffb94cb33814b2e43a359437")

sys.addaudithook(block)
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.update(CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
sys.path[:0] = [str(EXP / "procedure_replay"), str(EXP / "procedure")]

if sources:
    for name in ("native", "core.credit", "interface", "replay", "score", "first_message"):
        if name not in sources:
            continue
        module = ModuleType(name)
        folder = "procedure" if name == "native" else "procedure_replay"
        module.__file__ = str(EXP / folder / f"{name}.py")
        if name == "core.credit":
            module.__file__ = str(EXP.parent / "examples/emotional-companion/core/credit.py")
        sys.modules[name] = module
        exec(compile(sources[name], module.__file__, "exec"), module.__dict__)

import replay as rp
import score as audit
import interface as obs
import mempabench as mp
import native
import httpx
from langchain_openai import ChatOpenAI


def require(ok, why):
    if not ok:
        raise AssertionError(why)


def read(path):
    return json.loads(path.read_bytes())


def report_source():
    names = ("core.credit", "pilot_live", "first_message", "procedure_b5.policy", "procedure_b5.upstream.gates",
             "baselines", "local_endpoint", "verify_source")
    files = (rp, audit, obs, mp, native) + tuple(sys.modules[n] for n in names if n in sys.modules)
    return {Path(m.__file__).relative_to(EXP.parent).as_posix():
            sha256((sources[m.__name__] if m.__name__ in sources else Path(m.__file__).read_bytes())
                   .replace(b"\r\n", b"\n")).hexdigest() for m in files}


def count_positions(guide, attribute):
    """Visibility proxy only. A User row after a marker need not be a reaction."""
    positions = [m.end() for m in re.finditer(r"\[action: " + re.escape(attribute) + r"=[^\]\n]+\]", guide)]
    return (bool(positions), any("\nUser:" in guide[p:] for p in positions))


def visibility(views, probes, *, anchored):
    """Keep the same rank, chosen examples, character cap and common reader."""
    normal_clip = obs.clip
    counts = Counter()
    for q in probes:
        def window(text, capacity):
            orig = normal_clip(text, capacity)
            marker = text.find("[action: " + q.attribute + "=")
            if marker < 0 or len(text) <= capacity or capacity < 64:
                return orig
            # Same length, with a span centred on the relevant action instead of the edges.
            start = max(0, min(marker - capacity // 5, len(text) - capacity))
            return text[start:start + capacity]

        prefix = views[:q.cutoff]
        with patch.object(obs, "clip", window if anchored else normal_clip):
            guide = obs.retrieval(prefix, q)
        require(len(guide) <= obs.MAX_GUIDE, "reader capacity")
        has, user_after = count_positions(guide, q.attribute)
        counts["guides"] += 1
        counts["guide_chars"] += len(guide)
        counts["target_visible"] += has
        counts["later_user_marker_visible"] += user_after
        counts["any_marker_visible"] += "[action: " in guide
        counts["target_in_prefix"] += any(a == q.attribute for s in prefix for a, _ in obs.actions(s))
    return dict(counts)


def development(root):
    """The only data entry. No actor selector and no scoring function."""
    require((root / "user_a.tar.gz").is_file(), "Provide the already downloaded development archive")
    with patch.object(mp, "_answer_index", side_effect=AssertionError("No labels in this audit")):
        raw, probes = mp.load(root, actor="user_a")
    views = tuple(obs.compact(s) for s in raw)
    require(all(obs.actions(a) == obs.actions(b) for a, b in zip(raw, views, strict=True)), "lost marker")
    cuts = [p.cutoff for p in probes[:len(mp.PRE)]]
    counts = Counter(len(obs.actions(s)) for s in views)
    stats = {}
    for title, qs in [("early", probes[:len(mp.PRE)]), ("final", probes[len(mp.PRE):])]:
        stats[title] = {k: visibility(views, qs, anchored=k == "centred")
                        for k in ("original", "centred")}
        require(stats[title]["original"]["guide_chars"] == stats[title]["centred"]["guide_chars"],
                "counterfactual changed character budget")
    windows = [i for i, _, _ in rp.schedule("plain7", views, probes, ())]
    no_probe_windows = [i for i, _, _ in rp.schedule("plain7", views, (), ())]
    return {
        "sessions": len(views), "probes": len(probes), "early_cutoffs": cuts,
        "sessions_by_action_count": dict(counts),
        "same_attribute_multiple_actions": sum(len(dict(obs.actions(s))) != len(obs.actions(s))
                                              for s in views),
        "changes_without_action": sum(not obs.actions(views[t]) for t in cuts),
        "clipped_sessions": sum(a != b for a, b in zip(raw, views, strict=True)),
        "rendered_chars": [sum(len(obs.render(s)) for s in sequence) for sequence in (raw, views)],
        "seven_session_endpoints": windows, "without_probe_flush": no_probe_windows,
        "retrieval": stats,
    }


@contextmanager
def synthetic_transport(tool_script=()):
    """Run real LangChain serialization and native accounting on a mock transport."""
    meter, seen = native.Meter(), []
    scripted = iter(tool_script)

    def exchange(request):
        require(request.url.host == "127.0.0.1", "mock only")
        body = json.loads(request.content)
        tag = body.get("response_format", {}).get("json_schema", {}).get("name", "tools")
        data = json.dumps(body["messages"], ensure_ascii=False)
        seen.append((tag, body.get("max_completion_tokens", body.get("max_tokens"))))
        future = "FUTURE-ONLY" in data
        if tag == "FeedbackRecord":
            reply = RESPONSE
        elif tag == "Revision":
            reply = {"guide": "FUTURE-ONLY" if future else "ordinary"}
        elif tag == "ActionChoice":
            reply = {"domain": "professional", "choice": "Detailed" if future else "Terse"}
        elif tag == "GeneralResponse":
            reply = {"logic": "synthetic", "update_prompt": False,
                     "new_prompt": "FUTURE-ONLY" if future else "ordinary"}
        elif tag == "tools":
            reply = {}
        else:
            raise AssertionError(f"Unexpected schema {tag}")
        message = dict(role="assistant", content=json.dumps(reply))
        if tag == "tools":
            name, values = next(scripted)
            require(name in {t["function"]["name"] for t in body["tools"]}, "Unexpected upstream call")
            message.update(content="", tool_calls=[dict(id=f"tool-{len(seen)}", type="function",
                               function=dict(name=name, arguments=json.dumps(values)))])
        return httpx.Response(200, json={
            "id": "stub", "object": "chat.completion", "created": 1, "model": "mock",
            "choices": [{"index": 0, "message": message,
                         "finish_reason": "tool_calls" if tag == "tools" else "stop"}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
        })

    with httpx.Client(transport=httpx.MockTransport(exchange), trust_env=False,
                      event_hooks={"request": [meter.start], "response": [meter.finish]}) as client:
        model = ChatOpenAI(model="lab-local", api_key="mock-only", base_url="http://127.0.0.1:1/v1",
                           use_responses_api=False, http_client=client, max_retries=0,
                           temperature=0., seed=1729, max_tokens=512)
        yield (model, meter, SimpleNamespace(poll=lambda: None)), seen


def settings(where):
    return SimpleNamespace(out=where, budget="cap", orders=["forward"], output=512)


def set_manifest(where, sessions, probes):
    args = settings(where)
    # Dummy local files acting only as signature inputs. No executable or model is opened.
    args.actor, args.seed = "user_a", 1729
    args.server = args.model = Path(__file__)
    info = rp.identity(args)
    if sources:
        # __file__ resolves imports relative to the installed project, but the
        # replayed source fingerprints must describe the pinned in-memory bytes.
        info["harness"] = sha256(sources["native"]).hexdigest()
        key = "examples/emotional-companion/core/credit.py"
        credit = sources["core.credit"]
        if key in info["code"]:
            info["code"][key] = (sha256(credit).hexdigest() if ARGS.profile == "6ef0afc" else
                                  rp.digest(credit.decode()))
        for name in ("replay", "interface"):
            body = sources[name]
            key = f"experiments/procedure_replay/{name}.py"
            info["code"][key] = (sha256(body).hexdigest() if ARGS.profile == "6ef0afc" else
                                  rp.digest(body.decode()))
    info.update(visible=rp.digest([obs.render(s) for s in sessions]),
                probe_sha=rp.digest([asdict(q) for q in probes]), sessions=len(sessions),
                messages=sum(len(s.messages) for s in sessions),
                original_chars=sum(len(obs.render(s)) for s in sessions),
                view_chars=sum(len(obs.render(s)) for s in sessions))
    rp.write_once(where / "config.json", info)
    return args


def fake_score(where, sessions, probes, arms):
    def synthetic(_, predictions, *, actor):
        require(actor == "user_a" and len(predictions) == len(probes), "synthetic only")
        return {"hits": sum(x == "Detailed" for x in predictions)}
    with patch.object(mp, "load", return_value=(sessions, probes)), patch.object(mp, "score", synthetic):
        return audit.score(where, None, "user_a", arms)


def scheduling(where, chat, *, corrupt=False):
    sessions, probes = (S, LATER), (Q,)
    args = set_manifest(where, sessions, probes)
    plan = list(rp.schedule("plain7", sessions, probes, ()))
    require([k for k, _, _ in plan] == [1, 2], "unexpected synthetic schedule")
    if corrupt:
        end, kind, _ = plan[0]
        plan[0] = (end, kind, obs.bundle(sessions))
    with patch.object(rp, "schedule", return_value=iter(plan)):
        trial = rp.run_arm(args, chat, "plain7", sessions, probes, (), [])
    # Restore the correct schedule before calling the scorer. An independent auditor
    # should detect the inconsistent original update key even though reads agree.
    require(not any(row["failure"] for row in trial["updates"]), "transport error")
    answer = trial["outcomes"]["forward"]["choices"][0]["choice"]
    expected = rp.digest(["plain7", "plain", obs.BASE, obs.bundle(sessions[:1])])
    key_ok = read(where / "plain7/edits/001.json")["key"] == expected
    try:
        score = fake_score(where, sessions, probes, ["plain7"])
    except ValueError:
        return dict(correct_update_key=key_ok, choice=answer, accepted=False)
    return dict(correct_update_key=key_ok, choice=answer, accepted=True,
                synthetic_hits=score["algorithms"]["plain7"]["outcomes"]["forward"]["metrics"]["hits"])


def barrier(where, chat):
    sessions, probes = (S,), (Q,)
    args = set_manifest(where, sessions, probes)
    rp.run_arm(args, chat, "none", sessions, probes, (), [])
    with patch.object(mp, "load", return_value=(sessions, probes)), \
            patch.object(mp, "score", return_value={"hits": 0}) as oracle:
        try:
            audit.score(where, None, "user_a", ["none", "plain7"])
            raise AssertionError("Partial group accepted")
        except (OSError, ValueError) as exc:
            return dict(rejection=type(exc).__name__, oracle_before_group_ready=oracle.call_count)


def official(where, chat, corrupt):
    """Call the installed prompt_memory factory, changing only its synthetic trajectory."""
    sessions, probes = (S, LATER), (Q,)
    args = set_manifest(where, sessions, probes)
    real = rp.optimize

    def intercept(model, policy, kind, data, limit):
        if corrupt:
            data += "\nFUTURE-ONLY"
        return real(model, policy, kind, data, limit)

    with patch.object(rp, "optimize", intercept):
        trial = rp.run_arm(args, chat, "prompt_memory7", sessions, probes, (), [])
    require(not any(row["failure"] for row in trial["updates"]), "Official optimizer failed")
    first = read(where / "prompt_memory7" / "edits/001.json")["http"]
    require(len(first) == 1 and first[0]["schema"] == "GeneralResponse", "Wrong upstream protocol")
    try:
        fake_score(where, sessions, probes, ["prompt_memory7"])
        accepted = True
    except ValueError:
        accepted = False
    return dict(accepted=accepted, choice=trial["outcomes"]["forward"]["choices"][0]["choice"],
                actual_wire_digest=first[0]["prompt_digest"],
                first_update_bit=first[0]["update_bit"], first_changed=trial["updates"][0]["changed"])


def nested_limit(where, chat, seen):
    def two_calls(model):
        for _ in range(2):
            rp.structured(model, obs.READER, "Synthetic", obs.choose_schema(Q), 48)
        return "should not finish"

    before = len(seen)
    args = (where / "test.json", "test", two_calls, chat, "edit", 1)
    row = rp.frozen_call(*args)
    again = rp.frozen_call(*args)
    require(row == again and row["error"], "Expected a cached budget failure")
    return dict(transport_attempts=len(seen) - before, recorded=len(row["http"]), error=row["error"])


def tooling(where, arm):
    """Exercise actual upstream multi-step calls, then isolate first and later transport checks."""
    improved = ("OptimizedPromptOutput", {"analysis": "test", "improved_prompt": "ordinary"})
    script = [improved] * 5 if arm == "metaprompt7" else [
        ("think", {"thought": "test"}),
        ("recommend", {"warrants_adjustment": True, "hypotheses": "test",
                       "full_recommendations": "test"}), improved,
    ]
    sessions = (S,) * 7
    probes = (obs.Probe(7, Q.context, Q.attribute, Q.options, Q.opening),)
    args = set_manifest(where, sessions, probes)
    with synthetic_transport(script) as (chat, seen):
        trial = rp.run_arm(args, chat, arm, sessions, probes, (), [])
    require(not trial["updates"][0]["failure"], f"{arm} failed")
    require(len(seen) == 1 + len(script), f"{arm} request count")
    checkpoint = where / arm / "edits/007.json"
    original = read(checkpoint)
    fake_score(where, sessions, probes, [arm])
    def mutate(index):
        event = read(checkpoint)
        event["http"][index]["prompt_digest"] = "f" * 64
        checkpoint.write_text(json.dumps(event), encoding="utf8")
        try:
            fake_score(where, sessions, probes, [arm])
            return True
        except ValueError:
            return False
        finally:
            checkpoint.write_text(json.dumps(original), encoding="utf8")
    return dict(first_changed_accepted=mutate(0), second_changed_accepted=mutate(1),
                edit_calls=len(script), wire_caps=sorted(set(seen)), correct_accepted=True)


def physical(where, chat, seen):
    sessions, probes = (S,), (Q,)
    args = set_manifest(where, sessions, probes)
    start = len(seen)
    readings, calls = rp.extract(chat, where, sessions)
    require(len(calls) == 1 and readings[0].usable, "real extraction serialization failed")
    main = rp.run_arm(args, chat, "none", sessions, probes, readings, calls)
    first = fake_score(where, sessions, probes, ["none"])
    second = rp.run_arm(args, chat, "facts", sessions, probes, readings, calls)
    both = fake_score(where, sessions, probes, ["none", "facts"])
    require(main["outcomes"]["forward"]["choices"][0]["choice"] == "Terse", "reader failed")
    require(second["shared_extraction"]["attempts"] == 1, "shared extractor failed")
    # Change the extractor's allowance and transport stage while keeping otherwise
    # valid predictions and aggregates. This does not edit project files.
    checkpoint = where / "signals/000.json"
    item = read(checkpoint)
    item.update(cap=0, stage="edit")
    checkpoint.write_text(json.dumps(item), encoding="utf8")
    try:
        fake_score(where, sessions, probes, ["facts"])
        accepted = True
    except ValueError:
        accepted = False
    return dict(none_reader_attempts=main["outcomes"]["forward"]["reader"]["attempts"],
                none_distinct_reported=first["distinct_http_for_selected"]["attempts"],
                combined_distinct_reported=both["distinct_http_for_selected"]["attempts"],
                combined_wire_attempts=len(seen)-start, wrong_extractor_stage_accepted=accepted)


def corrupt_reader_wire(where, chat):
    """Leave the cache key intact and change only data actually serialized to HTTP."""
    sessions, probes = (S, LATER), (Q,)
    args = set_manifest(where, sessions, probes)
    real = rp.structured

    def wrong(model, system, data, scheme, cap):
        return real(model, system, data + "\nFUTURE-ONLY", scheme, cap)

    with patch.object(rp, "structured", wrong):
        trial = rp.run_arm(args, chat, "none", sessions, probes, (), [])
    row = trial["outcomes"]["forward"]["choices"][0]
    actual = read(where / "reads" / (row["key"] + ".json"))["http"][0]
    intended = obs.reader_input(Q, obs.BASE)
    messages = [{"content": obs.READER, "role": "system"}, {"content": intended, "role": "user"}]

    def message_hash(rows):
        return sha256(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()

    require(actual["prompt_digest"] != message_hash(messages), "Probe failed to alter the transport")
    messages[1]["content"] += "\nFUTURE-ONLY"
    require(actual["prompt_digest"] == message_hash(messages), "Unexpected installed serializer order")
    try:
        fake_score(where, sessions, probes, ["none"])
        accepted = True
    except ValueError:
        accepted = False
    return dict(accepted=accepted, choice=row["choice"], submitted_payload_differs=True)


def interruption(where, chat, seen):
    path = where / "call.json"
    args = ("frozen", lambda model: rp.structured(model, obs.READER, "Synthetic", obs.choose_schema(Q), 48))
    broken = (*chat[:2], SimpleNamespace(poll=iter([None, 7]).__next__))
    start = len(seen)
    try:
        rp.frozen_call(path, *args, broken, "read", 1)
    except RuntimeError:
        pass
    require(path.with_suffix(".interrupted").is_file(), "expected an interrupted trace")
    try:
        row = rp.frozen_call(path, *args, chat, "read", 1)
        resumed = len(row["http"])
    except (ValueError, RuntimeError):
        resumed = None
    attempts = len(seen)-start
    parked = where / "stale.json"
    parked.with_suffix(".writing").write_text("incomplete", encoding="utf8")
    start = len(seen)
    errors = []
    for _ in range(2):
        try:
            rp.frozen_call(parked, *args, chat, "read", 1)
        except (OSError, ValueError, RuntimeError) as exc:
            errors.append(type(exc).__name__)
    return dict(actual_requests_including_interruption=attempts, resumed_record_requests=resumed,
                stale_write_errors=errors, stale_write_transport_attempts=len(seen)-start)


def pilot_check(where):
    """Isolate only pilot_live's checkpoint and export code. No graph, backend or generated data."""
    driver = ModuleType("pilot_live")
    path = EXP / "procedure/pilot_live.py"
    driver.__file__ = str(path)
    sys.modules["pilot_live"] = driver
    with patch.dict(sys.modules, pilot=SimpleNamespace(ARMS=("mock",))):
        body = sources["pilot_live"] if "pilot_live" in sources else path.read_bytes()
        exec(compile(body, driver.__file__, "exec"), driver.__dict__)
    calls = []

    @contextmanager
    def fake_backend(*args, **kwargs):
        checks = iter([None, None if calls else 1])
        yield None, None, SimpleNamespace(poll=checks.__next__)

    def arm(*args):
        calls.append(1)
        return dict(arm="mock", scenario="dummy", changes=[], probes=[], error=None, ms=1,
                    policy="POLICY_SENTINEL", http=[dict(stage="optimize", http=200, stop="stop",
                    schema="text", functions=["UNLISTED_FUNCTION"])])

    def run(resume):
        cli = [driver.__file__, "--out", str(where), "--model", "unused", "--server", "unused"]
        with patch.object(driver, "signature", return_value={"fake": True}), \
                patch.object(driver, "live", fake_backend), patch.object(driver, "run_one", arm), \
                patch.object(driver, "trajectories", return_value=[("dummy", [])]), \
                patch.object(sys, "argv", cli + (["--resume"] if resume else [])):
            return driver.main()

    try:
        run(False)
        raise AssertionError("Interrupted pilot unexpectedly succeeded")
    except RuntimeError:
        require((where / "dummy-mock.interrupted").is_file(), "Missing interrupted pilot")
    try:
        run(True)
    except (ValueError, RuntimeError):
        pass
    summary = where / "summary.json"
    exported = summary.read_text(encoding="utf8") if summary.exists() else ""
    return dict(mock_arm_attempts=len(calls), summary_after_interruption=summary.is_file(),
                policy_text_exported="POLICY_SENTINEL" in exported,
                unlisted_function_exported="UNLISTED_FUNCTION" in exported)


def audit_transport(where):
    with synthetic_transport() as (chat, seen), redirect_stdout(io.StringIO()):
        checks = {
            "honest": scheduling(where / "honest", chat),
            "future_injected": scheduling(where / "wrong_prefix", chat, corrupt=True),
            "reader_wire_only": corrupt_reader_wire(where / "wrong_reader", chat),
            "official": official(where / "official", chat, False),
            "official_injected": official(where / "wrong_official", chat, True),
            "multistep": {k: tooling(where / k, k) for k in ("gradient7", "metaprompt7")},
            "barrier": barrier(where / "barrier", chat),
            "nested_limit": nested_limit(where / "nested", chat, seen),
            "accounting": physical(where / "accounting", chat, seen),
            "recovery": interruption(where / "recover", chat, seen),
            "pilot_orchestration_only": pilot_check(where / "pilot"),
        }
        checks["wire_caps"] = sorted(set(seen))
        checks["requests"] = len(seen) + sum(1 + c["edit_calls"] for c in checks["multistep"].values())
        return checks


def history(*items):
    return obs.Session(tuple({"role": role, "content": content} for role, content in items))


A = "[action: verbosity=Detailed]"
B = "[action: verbosity=Terse]"
S = history(("user", "Write a report today."), ("assistant", A), ("user", "Too much detail for a report."))
LATER = history(("user", "FUTURE-ONLY change."), ("assistant", B), ("user", "This fits."))
Q = obs.Probe(1, "dialogue", "verbosity", tuple(obs.SETTINGS["verbosity"]), "Current task.")
RESPONSE = dict(domain="professional", attribute="verbosity", stance="reject", setting="Detailed",
                scope="unspecified", quote="Too much detail", fact="Write a report today.")


def signals():
    def verify(s=S, **override):
        return obs.verify(s, {**RESPONSE, **override})

    switched = history(("assistant", A), ("user", "Wait."), ("assistant", B), ("user", "Too much detail."))
    stale = verify(switched)
    overlap = verify(fact="detail for a report")
    whitespace = verify(fact="Too   much detail for a report.")
    request = verify(stance="request", quote="Write a report today.")
    false_label = verify(stance="accept", quote="Too much detail")
    unobserved = history(("user", "From now on prefer Detailed."))
    direct = verify(unobserved, stance="request", quote="prefer Detailed", scope="standing", fact="")
    temporary = verify(scope="temporary")
    positive = history(("assistant", A), ("user", "That was right."))
    clean_positive = verify(positive, stance="accept", quote="That was right", fact="")
    clean_negative = verify()
    key = ("professional", "verbosity")
    choices = {}
    for name, r, session in (("accepted", clean_positive, positive), ("rejected", clean_negative, S),
                             ("requested", direct, unobserved)):
        readings = (r,) * 8
        sessions = (session,) * 8
        plans = list(rp.schedule("pid_prompt", sessions, (), readings))
        choices[name] = {m: obs.typed(readings, m).get(("any", key[1]) if m == "last_global" else key)
                         for m in rp.TYPED}
        choices[name]["pid_calls"] = len(plans)
    return {
        "crossed_new_action": stale.reason, "overlapping_fact_retained": bool(overlap.fact),
        "spacing_variant_retained": bool(whitespace.fact),
        "request_without_semantic_support": request.reason,
        "reversed_stance": false_label.reason,
        "temporal_scope": temporary.reason,
        "all_invalid_windows": {arm: len(list(rp.schedule(arm, (S,) * 7, (), (temporary,) * 7)))
                                for arm in rp.CONTROLLED},
        "eight_repeated_signals": choices,
    }


def ties():
    """A durable choice is followed solely by rejections of that same choice."""
    changes = Counter()
    trials = 0
    example = {}
    for attr, options in list(obs.SETTINGS.items()):
        if len(options) != 3:
            continue
        for i, selected in enumerate(options):
            trials += 1
            request = "Please always choose " + selected
            complaint = "Stop using " + selected
            positive = history(("user", request))
            negative = history(("assistant", f"[action: {attr}={selected}]"), ("user", complaint))
            row = {**RESPONSE, "attribute": attr, "setting": selected, "fact": "", "scope": "standing"}
            yes = obs.verify(positive, dict(row, stance="request", quote=request))
            no = obs.verify(negative, dict(row, stance="reject", quote=complaint))
            require(yes.usable and no.usable, "Unusable synthetic preference")
            inputs = (yes,) * 2 + (no,) * 4
            for arm in ("point", "delete", "last", "vote"):
                def trace(order):
                    with patch.dict(obs.SETTINGS, {attr: order}):
                        def outcome(k):
                            result = obs.typed(inputs[:k], arm).get(("professional", attr))
                            return None if result is None else options.index(result)
                        return [outcome(k) for k in range(2, len(inputs) + 1)]
                # Keep the selected setting in place. Only interchange its two unnamed alternatives.
                remaining = iter(reversed([x for x in options if x != selected]))
                swapped = tuple(selected if x == selected else next(remaining) for x in options)
                normal, alternate = trace(options), trace(swapped)
                changes[arm] += normal[-1] != alternate[-1]
                if attr == "tone_formality" and i == 2:
                    example[arm] = [normal, alternate]
    return dict(cases=trials, final_changes=dict(changes), example=example)


def main():
    results = {"profile": ARGS.profile, "verification": signals(),
               "unnamed_alternatives": ties()}
    if ARGS.dev_root:
        results["development_features_only"] = development(ARGS.dev_root)
    with TemporaryDirectory(prefix=".review-", dir=HERE) as tmp:
        results["synthetic_only"] = audit_transport(Path(tmp))
    results["source_lf_sha256"] = report_source()
    results["runtime"] = native.fingerprint()
    dev_key = "development_features_only"
    fingerprints = {"offline": rp.digest({k: v for k, v in results.items() if k != dev_key})}
    if ARGS.dev_root:
        fingerprints["features"] = rp.digest(results[dev_key])
    if ARGS.check:
        reference = read(HERE / "checks.json")[ARGS.profile]
        for name, actual in fingerprints.items():
            require(reference[name] == actual, f"Unexpected {name} result in {ARGS.profile}")
    results["fingerprints"] = fingerprints
    print(json.dumps(results, sort_keys=True, ensure_ascii=True, indent=2))


main()
