"""Same offline ONNX transformations for all experiments. No answer labels here."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from fetch_encoders import fetch

BGE_ZH = "bge-small-zh-v1.5"
BGE_EN = "bge-small-en-v1.5"
E5 = "multilingual-e5-small"
RERANK = "bge-reranker-base"
MINI = "ms-marco-MiniLM-L-6-v2"
PREFIX = {BGE_ZH: "为这个句子生成表示以用于检索相关文章：",
          BGE_EN: "Represent this sentence for searching relevant passages: ",
          E5: "query: "}


class Encoder:
    def __init__(self, root: Path, name: str, threads: int = 3, max_tokens: int = 512):
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        import onnxruntime as ort
        from tokenizers import Tokenizer
        fetch(root, name, offline=True)
        directory = root / name
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(directory / "onnx" / "model_quantized.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        self.names = {x.name for x in self.session.get_inputs()}
        self.name = name
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=max_tokens)
        token = "<pad>" if name in (E5, RERANK) else "[PAD]"
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id(token), pad_token=token)
        self.truncated = 0
        self.calls = 0

    def _predict(self, items, batch):
        if not items:
            raise ValueError("Empty input")
        outputs = []
        for start in range(0, len(items), batch):
            tokens = self.tokenizer.encode_batch(items[start:start + batch])
            self.truncated += sum(bool(x.overflowing) for x in tokens)
            inputs = {name: np.array([getattr(x, attr) for x in tokens], dtype=np.int64)
                      for name, attr in (("input_ids", "ids"), ("token_type_ids", "type_ids"),
                                         ("attention_mask", "attention_mask")) if name in self.names}
            hidden = self.session.run(None, inputs)[0]
            self.calls += 1
            if self.name in (RERANK, MINI):
                outputs.append(hidden[:, 0])
                continue
            if self.name == E5:
                mask = inputs["attention_mask"][:, :, None].astype(np.float32)
                pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1)
            else:
                pooled = hidden[:, 0, :]
            outputs.append(pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12))
        result = np.concatenate(outputs, axis=0)
        if not np.isfinite(result).all():
            raise ValueError("Non-finite encoder output")
        return result

    def encode(self, texts, *, query=False, batch=32):
        prefix = PREFIX[self.name] if query else ("passage: " if self.name == E5 else "")
        return self._predict([prefix + t for t in texts], batch)

    def scores(self, pairs, *, batch=16):
        if self.name not in (RERANK, MINI):
            raise TypeError("Pair scoring requires a cross-encoder")
        return self._predict(list(pairs), batch)
