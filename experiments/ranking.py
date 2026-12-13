"""Label-free sparse lexical scoring and rank fusion."""
from __future__ import annotations

from collections import Counter
import math
import re


def terms(text: str) -> list[str]:
    parts = []
    for token in re.findall(r"[a-z]+(?:'[a-z]+)?|\d+|[\u3400-\u9fff]+", text.lower()):
        if token.isascii():
            parts.append(token)
        else:
            parts.extend(token)
            parts.extend(token[i:i + 2] for i in range(len(token) - 1))
    return parts


def bm25(query: str, docs: list[str], k1=1.2, b=0.75) -> list[float]:
    texts = [terms(text) for text in docs]
    avg = sum(map(len, texts)) / max(1, len(texts)) or 1.0
    counts = [Counter(t) for t in texts]
    freq = Counter(word for count in counts for word in count)
    q = terms(query)
    idf = {w: math.log1p((len(texts) - freq[w] + 0.5) / (freq[w] + 0.5)) for w in set(q)}
    out = []
    for words, text in zip(counts, texts):
        penalty = k1 * (1 - b + b * len(text) / avg)
        out.append(sum(idf[w] * words[w] * (k1 + 1) / (words[w] + penalty)
                       for w in q if words[w]))
    return out


def order(scores):
    return sorted(range(len(scores)), key=lambda i: -scores[i])


def rrf(*scores, offset=60):
    """Ties get mean reciprocal-rank weight. A flat ranking cannot add a preference."""
    fused = [0.0] * len(scores[0])
    for ranking in scores:
        if len(ranking) != len(fused):
            raise ValueError("Unequal candidate pools")
        indices = order(ranking)
        start = 0
        while start < len(indices):
            end = start + 1
            while end < len(indices) and ranking[indices[end]] == ranking[indices[start]]:
                end += 1
            weight = sum(1 / (offset + rank + 1) for rank in range(start, end)) / (end - start)
            for j in range(start, end):
                fused[indices[j]] += weight
            start = end
    return fused
