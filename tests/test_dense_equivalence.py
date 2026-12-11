import numpy as np
import pytest

from agentic_data.catalog.embed import HashingEmbedder, l2_normalize
from agentic_data.catalog.index import DenseIndex
from tests.test_retrieval import snap
from agentic_data.catalog.documents import build_documents


def _embedders():
    out = [HashingEmbedder()]
    try:
        from agentic_data.catalog.embed import SentenceTransformerEmbedder

        out.append(SentenceTransformerEmbedder())
    except Exception:  # noqa: BLE001 - optional extra not installed / model unavailable offline
        pass
    return out


@pytest.mark.parametrize("emb", _embedders(), ids=lambda e: e.name)
def test_faiss_matches_numpy_bruteforce(emb):
    docs = build_documents(snap())
    idx = DenseIndex.build(docs, emb)
    mat = l2_normalize(emb.encode([d.text for d in docs]))
    for q in ["units sold per territory", "order date", "customer signup", "category of product"]:
        qv = l2_normalize(emb.encode([q]))[0]
        expected = np.argsort(-(mat @ qv), kind="stable")[:5]
        got = idx.search(qv, 5)
        assert [d.doc_id for d, _ in got][:3] == [docs[i].doc_id for i in expected][:3]
        assert np.allclose(sorted([s for _, s in got], reverse=True),
                           sorted((mat @ qv)[expected], reverse=True), atol=1e-5)
