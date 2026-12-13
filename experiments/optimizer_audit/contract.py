"""No model calls, no mock responses. Inspect real bindings and local type contracts."""
from __future__ import annotations

import ast
from collections import Counter
from hashlib import sha256
from importlib import metadata
import inspect
import json
from pathlib import Path
import sys
from textwrap import dedent

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit

PINNED = {
    "langmem/prompts/metaprompt.py": "7bd6964f981d8614e9e51ca0358dbe3530e36c5c31866efc051dadd23430d505",
    "langchain_openai/chat_models/base.py": "1be7c48ae74b2552001301ce471fae8e39b79d15e79d544d86cd613fd0a9d71d",
    "trustcall/_base.py": "a2102f4a66dd724e028412f7730a205de5f6e731a43076f3fce77e5f6b2e907e",
    "trustcall/_validation_node.py": "1b9148fb22f166de3b552e41046122c061350aa0d93775801842ce5a7839d388",
}

PRESETS = {
    "default_512": {},
    "direct_512": {"max_reflection_steps": 1, "min_reflection_steps": 1},
    "short_512": {"max_reflection_steps": 2, "min_reflection_steps": 1},
    "three_512": {"max_reflection_steps": 3, "min_reflection_steps": 1},
    "reflect_512": {"max_reflection_steps": 3, "min_reflection_steps": 3},
    "default_1024": {},
}


def verify(meta):
    for package, expected in meta["packages"].items():
        audit.check(metadata.version(package) == expected, "Use the locked LangMem environment")
    for path, expected in PINNED.items():
        distribution = metadata.distribution(path.split("/")[0].replace("_", "-"))
        audit.check(audit.fingerprint(distribution.locate_file(path)) == expected, "Wrong client sources")
    root = Path(metadata.distribution("langmem").locate_file("langmem"))
    tree = sha256()
    for path in sorted(root.rglob("*.py")):
        tree.update(path.relative_to(root).as_posix().encode() + b"\0"
                    + sha256(path.read_bytes().replace(b"\r\n", b"\n")).digest())
    audit.check(tree.hexdigest() == meta["langmem_sources"], "Wrong upstream source tree")


def branch_spec(optimizer):
    """Fail closed on source drift. Inspect branch syntax, do not run its model loop."""
    method = ast.parse(dedent(inspect.getsource(optimizer._reflect_then_update)))
    main, = [n for n in ast.walk(method) if isinstance(n, ast.For) and ast.unparse(n.target) == "ix"]
    outer = main.body[0]
    inner = outer.body[0]
    audit.check(ast.unparse(main.iter) == "range(self._final_config['max_reflection_steps'])"
                and ast.unparse(outer.test) == "ix < self._final_config['max_reflection_steps'] - 1"
                and ast.unparse(inner.test) == "ix < self._final_config['min_reflection_steps'] - 1"
                and ast.unparse(inner.body[0]) == "chain = self.reflect_chain"
                and ast.unparse(inner.orelse[0]) == "chain = any_chain"
                and ast.unparse(outer.orelse[0]) == "response = final_chain.invoke(messages)"
                and ast.unparse(outer.orelse[-1]) == "return response['responses'][0]",
                "Optimizer control flow changed")
    audit.check(any(isinstance(node, ast.For) and ast.unparse(node.iter) == "ai_msg.tool_calls or []"
                    for node in main.body), "Unexpected tool-result insertion")
    cfg = optimizer._final_config
    hi, lo = cfg["max_reflection_steps"], cfg["min_reflection_steps"]
    audit.check(1 <= lo <= hi, "Invalid experimental bounds")
    return ["reflect" if ix < lo-1 else "any" for ix in range(hi-1)] + ["final"]


def bindings(chain):
    """Inspect the installed Trustcall graph's real bound ChatOpenAI arguments."""
    node = chain.steps[1].nodes["extract"].bound.func.__self__
    audit.check(type(node).__name__ == "_Extract", "Wrong binding")
    return node.bound_llm.kwargs


def binding_choice(rule):
    # The client binds tool_choice; the receipt meter stores it as choice.
    return audit.choice({"choice": rule["tool_choice"]})


def template(optimizer, guide, data, instructions):
    p, update, history = optimizer._process_sessions_and_prompt(
        {"trajectories": data, "prompt": {"prompt": guide, "update_instructions": instructions}})
    audit.check((p, update, history) == (guide, instructions, data), "String input unexpectedly altered")
    text = optimizer._final_config["metaprompt"].format(
        prompt=p, update_instructions=update, trajectories=history)
    return [{"role": "user", "content": text}]


def case_contract(final_chain):
    """Exercise schema and serialization primitives only, never a chat transport."""
    from langchain_core.messages import AIMessage
    from langchain_openai.chat_models.base import _convert_message_to_dict, _convert_dict_to_message
    from langmem.utils import get_prompt_extraction_schema
    schema = get_prompt_extraction_schema("")
    description = schema.model_json_schema()
    audit.check(set(description["required"]) == {"analysis", "improved_prompt"}
                and {"type": "null"} in description["properties"]["improved_prompt"]["anyOf"],
                "Output schema changed")
    try:
        schema.model_validate({"analysis": "", "improved_prompt": None})
    except TypeError:
        null_result = "TypeError"
    else:
        raise AssertionError("Pinned null-field behavior changed")

    # Type edges, not purported generations. The lone brace is an invalid JSON token.
    empty = AIMessage(id="u", content="")
    broken = _convert_dict_to_message({"role": "assistant", "id": "v", "tool_calls": [{
        "type": "function", "id": "i", "function": {"name": audit.FINAL, "arguments": "{"}}]})
    pure = final_chain.last.func
    audit.check(pure.__name__ == "filter_state", "Not the terminal pure-state filter")
    out = {}
    for category, message in (("empty", empty), ("invalid_argument", broken)):
        state = pure({"messages": [message], "msg_id": message.id, "attempts": 1})
        serialized = _convert_message_to_dict(message)
        try:
            state["responses"][0]
        except IndexError:
            failure = "IndexError"
        else:
            raise AssertionError("Unexpected typed result")
        out[category] = dict(messages=len(state["messages"]), responses=len(state["responses"]),
                             valid_calls=len(message.tool_calls), invalid_calls=len(message.invalid_tool_calls),
                             serialized_calls=len(serialized.get("tool_calls", [])), access=failure)
        audit.check(out[category]["messages"] == 1 and out[category]["valid_calls"] == 0 and
                    out[category]["serialized_calls"] == out[category]["invalid_calls"] ==
                    int(category == "invalid_argument"), "Serialization contract drift")
    return dict(states=out, required_nullable_field_validation=null_result)


def run(args):
    audit.offline()
    source = audit.load(args)
    stage, obs, *_ = source
    meta = stage["run"]
    verify(meta)
    import httpx
    from langchain_openai import ChatOpenAI
    from langmem import create_prompt_optimizer

    # Construct the official client solely to access the factory's tool bindings
    # and pure payload serializer. No invoke, generate, request or mock transport.
    windows = {k: list(audit.receipts(k, args, source))
               for k in ("metaprompt7", "signal_metaprompt7")}
    output = {}
    with httpx.Client(trust_env=False) as client:
        for cap in (512, 1024):
            model = ChatOpenAI(model="lab-local", base_url="http://127.0.0.1:1/v1",
                               api_key="offline-contract-only", use_responses_api=False, max_retries=0,
                               timeout=150, temperature=0., seed=meta["seed"], max_tokens=cap,
                               http_client=client)
            for tag, cfg in PRESETS.items():
                if not tag.endswith("_"+str(cap)):
                    continue
                optimizer = create_prompt_optimizer(model, kind="metaprompt", config=cfg or None)
                phases = branch_spec(optimizer)
                any_chain, final_chain = optimizer._get_extractors(model, obs.BASE)
                rules = {k: bindings(v) for k, v in (("any", any_chain), ("final", final_chain),
                                                     ("reflect", optimizer.reflect_chain))}
                names = {k: [s["function"]["name"] for s in r["tools"]] for k, r in rules.items()}
                audit.check(names == {"any": ["think", "critique", audit.FINAL],
                                      "reflect": ["think", "critique"], "final": [audit.FINAL]}
                            and binding_choice(rules["final"]) == "forced"
                            and binding_choice(rules["any"]) == binding_choice(rules["reflect"]) == "required",
                            "Changed extractor tools")
                if tag == "default_512":
                    audit.check(phases == ["any"]*4+["final"], "Not the audited default")
                    type_checks = case_contract(final_chain)
                stats = {}
                for arm, records in windows.items():
                    matched = Counter()
                    for policy, data, update, steps in records:
                        audit.check(policy == obs.BASE and update["failure"], "Expected old guide after failure")
                        msg = template(optimizer, policy, data, obs.INSTRUCTIONS)
                        payload = model._get_request_payload(msg, **rules[phases[0]])
                        prior = steps[0]
                        audit.check(payload["max_completion_tokens"] == cap and not payload["stream"],
                                    "Token cap or streaming drift")
                        match = audit.digest(payload) == prior["body"]
                        same_prompt = audit.digest(payload["messages"], sorted_keys=False) == prior["prompt_digest"]
                        audit.check(same_prompt and match == (cap == 512 and phases[0] == "any"),
                                    "First payload match differs from structural prediction")
                        matched["windows"] += 1
                        matched["first_body_equal"] += match
                        matched["first_messages_equal"] += same_prompt
                    stats[arm] = dict(matched)
                output[tag] = dict(schedule=phases, output_cap=cap,
                                   first_tool_choice=binding_choice(rules[phases[0]]), receipts=stats)
    return dict(scope="structural audit, no optimizer or model execution", recipes=output,
                pure_type_checks=type_checks, stage_sha256_lf=audit.STAGE_SHA,
                sources=PINNED, audit_sha256_lf=audit.fingerprint(Path(audit.__file__)),
                script_sha256_lf=audit.fingerprint(Path(__file__)))


if __name__ == "__main__":
    print(json.dumps(run(audit.cli()), sort_keys=True, indent=2, allow_nan=False))
