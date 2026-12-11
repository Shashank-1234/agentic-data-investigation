"""Embedding backends for the schema index.

``SentenceTransformerEmbedder`` (local, pinned model + revision) is the real backend.
``HashingEmbedder`` is a deterministic dependency-free backend used in CI and as an explicitly
labelled fallback; manifests record which one produced an index.
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

DEFAULT_ST_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Pinned HF revision of all-MiniLM-L6-v2 (Apache-2.0, 384-dim), verified 2026-12-10.
DEFAULT_ST_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


class Embedder(Protocol):
    name: str
    dim: int

    def encode(self, texts: list[str]) -> np.ndarray: ...


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype="float32")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


_TOKEN_RE = re.compile(r"[A-Za-z]+|\d+")


def split_identifier(text: str) -> list[str]:
    """Split snake_case, camelCase and punctuation into lowercase tokens."""
    out = []
    for raw in _TOKEN_RE.findall(re.sub(r"([a-z])([A-Z])", r"\1 \2", text)):
        out.append(raw.lower())
    return out


class HashingEmbedder:
    """Signed feature hashing over word tokens and character trigrams. Deterministic."""

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _features(self, text: str) -> list[str]:
        toks = split_identifier(text)
        feats = [f"w:{t}" for t in toks]
        for t in toks:
            padded = f"#{t}#"
            feats.extend(f"c:{padded[i:i + 3]}" for i in range(len(padded) - 2))
        return feats

    def encode(self, texts: list[str]) -> np.ndarray:
        mat = np.zeros((len(texts), self.dim), dtype="float32")
        for i, text in enumerate(texts):
            for f in self._features(text):
                h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
                mat[i, h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return l2_normalize(mat)


class SentenceTransformerEmbedder:
    def __init__(self, model: str = DEFAULT_ST_MODEL, revision: str = DEFAULT_ST_REVISION,
                 device: str = "cpu"):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model, revision=revision, device=device)
        self.dim = int(self._model.get_sentence_embedding_dimension())
        self.name = f"st:{model}@{revision[:12]}"

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(texts, batch_size=64, show_progress_bar=False,
                                  normalize_embeddings=False, convert_to_numpy=True)
        return l2_normalize(vecs)


def make_embedder(kind: str = "auto") -> Embedder:
    if kind == "hashing":
        return HashingEmbedder()
    if kind in ("st", "auto"):
        try:
            return SentenceTransformerEmbedder()
        except ImportError:
            if kind == "st":
                raise
    return HashingEmbedder()
