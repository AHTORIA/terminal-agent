"""R10. Encode task/action panels locally without supervision or source-position flags.

One ONNX item per forward pass: no dynamic quantization effects across scenarios.
Cache repeated synthetic strings only in an isolated experiment directory. Cache keys,
premises and hypotheses are neither shared with the app nor included in the export.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from event_data import crossed, decode
from fetch_nli import files, NLI


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                                     sort_keys=True, allow_nan=False).encode()).hexdigest()


def save(path, obj):
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf8", newline="\n")
    tmp.rename(path)


def panels(topic, actions, event):
    """Rows: neutral, previous option 0, previous option 1. Columns: both actions."""
    refs = (f"I am choosing my {topic}.", *(f"My previous choice for my {topic} was {a}." for a in actions))
    for i, ref in enumerate(refs):
        for j, option in enumerate(actions):
            hypothesis = f"{option} is a suitable choice for my {topic} now."
            yield i, j, (ref, hypothesis), (ref + " " + event, hypothesis)


def attributes(task):
    for text in task.turns:
        yield task.topic, task.actions, text


def tasks(data, split, unlock):
    # Only public query views reach this function. The layer generating the six-cell
    # matched trials needs labels; their ordering and identities never reach the model.
    for task, _ in decode(data, split, unlock):
        yield task
    for _, cells, _ in crossed(data, split, unlock):
        for task, _ in cells or ():
            yield task


def contexts(data, split, unlock):
    items = {slot for t in tasks(data, split, unlock) for slot in attributes(t)}
    pairs = set()
    for slot in items:
        for _, _, left, right in panels(*slot):
            pairs.update((left, right))
    return sorted(pairs, key=digest)


class NLIModel:
    def __init__(self, root, name, threads):
        src = files(root, name)
        self.tokenizer = Tokenizer.from_file(str(src["tokenizer.json"]))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        cfg = json.loads(src["config.json"].read_bytes())
        self.idx = [next(int(i) for i, v in cfg["id2label"].items() if v.lower() == k)
                    for k in ("entailment", "contradiction", "neutral")]
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        opt.inter_op_num_threads = 1
        opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opt.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self.engine = ort.InferenceSession(str(next(v for p, v in src.items() if p.endswith(".onnx"))),
                                           opt, providers=["CPUExecutionProvider"])
        self.inputs = tuple(i.name for i in self.engine.get_inputs())

    def __call__(self, premise, hypothesis):
        enc = self.tokenizer.encode(premise, hypothesis)
        size = len(enc.ids)
        if size > 512:
            raise ValueError("Sentence pair too long")
        tensors = {"input_ids": enc.ids, "attention_mask": enc.attention_mask, "token_type_ids": enc.type_ids}
        values = self.engine.run(None, {n: np.asarray([tensors[n]], dtype=np.int64) for n in self.inputs})[0]
        if values.shape != (1, 3) or not np.isfinite(values).all():
            raise ValueError("Bad NLI scores")
        return values[0, self.idx].tolist(), size


def config(split, pairs, model, threads):
    here = Path(__file__).resolve().parent
    code = {name: hashlib.sha256((here / name).read_bytes()).hexdigest()
            for name in ("event_data.py", "event_panels.py", "upstream.py", "fetch.py", "fetch_nli.py",
                         "pins.json", "nli_pins.json", "protocol.json")}
    return dict(split=split, model=model, version=NLI[model], ort=ort.__version__, numpy=np.__version__,
                code=code, threads=threads, batches=1, n=len(pairs), inputs=digest(pairs))


def part(rows, values):
    if [row[0] for row in rows] != [digest(v) for v in values]:
        raise ValueError("Inputs changed")
    if any(len(row) != 4 or len(row[1]) != 3 or not np.isfinite(row[1]).all()
           or not 0 < row[2] <= 512 or row[3] < 0 for row in rows):
        raise ValueError("Unrecognized score file")


def compute(root, encoders, pairs, settings, resume):
    root.mkdir(exist_ok=True, parents=True)
    cfg = root / "settings.json"
    if cfg.exists():
        if not resume or json.loads(cfg.read_bytes()) != settings:
            raise ValueError("Run already exists or changed")
    else:
        if any(root.iterdir()):
            raise ValueError("Choose a new directory")
        save(cfg, settings)
    model = NLIModel(encoders, settings["model"], settings["threads"])
    hashes = {}
    started = time.perf_counter()
    for offset in range(0, len(pairs), 128):
        path = root / f"part-{offset:06d}.json"
        values = pairs[offset:offset+128]
        if path.is_file():
            rows = json.loads(path.read_bytes())
            part(rows, values)
        else:
            rows = []
            for pair in values:
                t = time.perf_counter()
                logits, size = model(*pair)
                rows.append([digest(pair), logits, size, round((time.perf_counter() - t) * 1000, 4)])
            part(rows, values)
            save(path, rows)
            if offset % 512 == 0 or offset + len(rows) == len(pairs):
                print(offset + len(rows), len(pairs), round(time.perf_counter() - started, 2), flush=True)
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if (root / "done.json").is_file():
        if json.loads((root / "done.json").read_bytes()) != hashes:
            raise ValueError("Completion hashes changed")
    else:
        save(root / "done.json", hashes)


def read(root, pairs, settings):
    if settings != json.loads((root / "settings.json").read_bytes()):
        raise ValueError("Configuration does not match input manifest")
    hashes = json.loads((root / "done.json").read_bytes())
    predictions, timings, tokens = {}, [], []
    for offset in range(0, len(pairs), 128):
        path = root / f"part-{offset:06d}.json"
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[path.name]:
            raise ValueError("Changed result")
        rows = json.loads(path.read_bytes())
        subset = pairs[offset:offset+128]
        part(rows, subset)
        for v, (_, logits, size, ms) in zip(subset, rows, strict=True):
            predictions[v] = logits
            timings.append(ms)
            tokens.append(size)
    if len(predictions) != len(pairs) or len(hashes) != (len(pairs) + 127) // 128:
        raise ValueError("Prediction coverage")
    cost = dict(calls=len(timings), tokens=sum(tokens), mean_ms=float(np.mean(timings)),
                p95_ms=float(np.quantile(timings, .95)), max_tokens=max(tokens), total_ms=sum(timings))
    return predictions, cost


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--encoders", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--split", choices=("dev", "holdout"), default="dev")
    parser.add_argument("--release-holdout", action="store_true")
    parser.add_argument("--model", choices=NLI, default="mini")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.threads <= 8:
        raise ValueError("Invalid CPU budget")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    requests = contexts(args.data, args.split, args.release_holdout)
    manifest = config(args.split, requests, args.model, args.threads)
    print("R10", args.split, args.model, len(requests), manifest["inputs"], flush=True)
    compute(args.out, args.encoders, requests, manifest, args.resume)
    print(read(args.out, requests, manifest)[1])
