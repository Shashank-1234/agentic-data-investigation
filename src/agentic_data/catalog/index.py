"""Per-database FAISS IndexFlatIP over L2-normalized catalog document embeddings.

Exact inner-product search (= cosine on normalized vectors). The index returns document IDs only.
Persisted indexes are loaded only from our own artifact directory and verified against a recorded
SHA-256 + metadata before use; untrusted FAISS files are never deserialized.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from agentic_data.catalog.documents import CatalogDoc
from agentic_data.catalog.embed import Embedder, l2_normalize


@dataclass
class DenseIndex:
    db_id: str
    schema_id: str
    embedder_name: str
    docs: list[CatalogDoc]
    index: faiss.Index

    @classmethod
    def build(cls, docs: list[CatalogDoc], embedder: Embedder) -> DenseIndex:
        if not docs:
            raise ValueError("no documents")
        vecs = l2_normalize(embedder.encode([d.text for d in docs]))
        idx = faiss.IndexFlatIP(vecs.shape[1])
        idx.add(vecs)
        return cls(docs[0].db_id, docs[0].schema_id, embedder.name, docs, idx)

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[CatalogDoc, float]]:
        q = l2_normalize(query_vec.reshape(1, -1))
        k = min(k, len(self.docs))
        scores, ids = self.index.search(q, k)
        out = []
        for s, i in zip(scores[0], ids[0]):
            if i >= 0:
                out.append((self.docs[i], float(s)))
        # deterministic tie-break by doc_id
        out.sort(key=lambda x: (-round(x[1], 6), x[0].doc_id))
        return out

    # ------------------------------------------------------------ persistence
    def save(self, directory: Path) -> dict:
        directory.mkdir(parents=True, exist_ok=True)
        ipath = directory / f"{self.db_id}.faiss"
        faiss.write_index(self.index, str(ipath))
        meta = {
            "db_id": self.db_id, "schema_id": self.schema_id, "embedder": self.embedder_name,
            "n_docs": len(self.docs), "dim": self.index.d, "metric": "inner_product_normalized",
            "index_type": "IndexFlatIP", "faiss_version": faiss.__version__,
            "index_sha256": _sha256(ipath),
            "docs": [d.model_dump() for d in self.docs],
        }
        (directory / f"{self.db_id}.meta.json").write_text(json.dumps(meta))
        return {k: v for k, v in meta.items() if k != "docs"}

    @classmethod
    def load(cls, directory: Path, db_id: str, schema_id: str, embedder_name: str) -> DenseIndex | None:
        ipath = directory / f"{db_id}.faiss"
        mpath = directory / f"{db_id}.meta.json"
        if not ipath.exists() or not mpath.exists():
            return None
        meta = json.loads(mpath.read_text())
        if (meta.get("schema_id") != schema_id or meta.get("embedder") != embedder_name
                or meta.get("index_sha256") != _sha256(ipath)):
            return None  # stale or tampered: rebuild
        idx = faiss.read_index(str(ipath))
        docs = [CatalogDoc.model_validate(d) for d in meta["docs"]]
        if idx.ntotal != len(docs):
            return None
        return cls(db_id, schema_id, embedder_name, docs, idx)


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()
