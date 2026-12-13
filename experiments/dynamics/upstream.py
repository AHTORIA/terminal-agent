"""Read only audited, digest-pinned offline render/parse code from the two authors."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import random
import re
import urllib.request

PINS = json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf8"))
MAPPING = {
    "event/generate_v2.py": ({"build_conversation", "render"},
                             {"FILLER", "MEMORY_NOTE", "MEMORY_HEADER", "HEADER", "ASK_FRAMES",
                              "ASK_FIRSTPERSON", "ASK_NATURAL", "ANSWER_INSTRUCTION"}),
    "event/parsing.py": ({"split_reasoning", "_norm", "_match", "_letter_ref", "_placeholder_echo",
                          "extract_answer_natural", "extract_answer"},
                         {"THINK_OPEN", "THINK_CLOSE", "TAG", "TAG_OPEN_ONLY", "LOOSE", "LETTER_REF", "PLACEHOLDER"}),
    "horizon/evaluate.py": ({"parse_conversations", "build_question", "build_prompt", "extract_letter"}, set()),
}


def verified(root, name, *, download=False):
    entry = PINS[name]
    path = root / "protocol" / name
    if not path.exists() and download:
        with urllib.request.urlopen("https://raw.githubusercontent.com/" + entry["path"], timeout=40) as source:
            data = source.read(150_000)
    else:
        data = path.read_bytes()
    if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != entry["oid"]:
        raise ValueError("Unrecognized author source")
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as dest:
            dest.write(data)
    return data


def reader(root, name, *, download=False):
    """Exclude all API access, imports, data lookup, main calls and evaluation loops."""
    funcs, constants = MAPPING[name]
    tree = ast.parse(verified(root, name, download=download))
    selected, found = [], set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in funcs:
            found.add(node.name)
            selected.append(node)
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            key = node.targets[0].id
            if key in constants:
                found.add(key)
                selected.append(node)
    if found != funcs | constants:
        raise ValueError(f"Missing definitions {found ^ (funcs | constants)}")
    env = dict(re=re, random=random, json=json)
    exec(compile(ast.Module(body=selected, type_ignores=[]), name, "exec"), env)
    return {key: env[key] for key in funcs}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--download", action="store_true")
    opts = cli.parse_args()
    for filename in MAPPING:
        print(filename, sorted(reader(opts.data, filename, download=opts.download)), flush=True)
