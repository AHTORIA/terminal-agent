"""Optional local BGE, with an explicit digest for each read-only model asset.

No model downloads, user-text cache, tokenizer workers or GPU in this path.
"""
from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
from pathlib import Path

TOKENIZER = "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26"
WEIGHTS = "15b717c382bcb518ba457b93ea6850ede7f4f1cd8937454aa06972366cd19bcc"
PREFIX = "为这个句子生成表示以用于检索相关文章："


def _verified(path: Path, digest: str) -> bytes:
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError("本地语义检索文件不匹配。")
    return data


class LocalEncoder:
    def __init__(self, root: Path):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_str(_verified(root / "tokenizer.json", TOKENIZER).decode("utf-8"))
        self.tokenizer.enable_truncation(max_length=384)
        self.tokenizer.no_padding()
        self.pad = self.tokenizer.token_to_id("[PAD]")
        config = ort.SessionOptions()
        config.intra_op_num_threads = config.inter_op_num_threads = 1
        config.add_session_config_entry("session.intra_op.allow_spinning", "0")
        config.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self.session = ort.InferenceSession(_verified(root / "onnx" / "model_quantized.onnx", WEIGHTS),
                                            config, providers=["CPUExecutionProvider"])
        self.names = {x.name for x in self.session.get_inputs()}

    def encode(self, texts: list[str]):
        import numpy as np

        vectors = []
        for offset in range(0, len(texts), 16):
            batch = [self.tokenizer.encode(text) for text in texts[offset:offset + 16]]
            width = max(len(token.ids) for token in batch)
            ids = np.full((len(batch), width), self.pad, dtype=np.int64)
            mask = np.zeros_like(ids)
            kinds = np.zeros_like(ids)
            for j, t in enumerate(batch):
                ids[j, :len(t.ids)] = t.ids
                mask[j, :len(t.ids)] = 1
                kinds[j, :len(t.ids)] = t.type_ids
            inputs = {"input_ids": ids, "attention_mask": mask, "token_type_ids": kinds}
            hidden = self.session.run(None, {k: inputs[k] for k in self.names})[0][:, 0]
            vectors.append(hidden / np.maximum(np.linalg.norm(hidden, axis=1, keepdims=True), 1e-12))
        result = np.concatenate(vectors)
        if not np.isfinite(result).all():
            raise ValueError("无效的检索向量。")
        return result

    def similarity(self, history: list[str], request: str):
        """Cosines on the approved set. Query and passage batches never share adaptive scales."""
        if not history:
            return [], []
        history_vectors = self.encode(history)
        plain, query = self.encode([request, PREFIX + request])
        related = history_vectors @ history_vectors.T
        query_scores = history_vectors @ (.55 * plain + .45 * query)
        return query_scores.tolist(), related.tolist()


@lru_cache(maxsize=1)
def load_encoder(root: str) -> LocalEncoder:
    """Cache only the model. Calls never return a shared request buffer."""
    return LocalEncoder(Path(root).resolve())
