import numpy as np

from agentic_data.catalog.context import render_schema
from agentic_data.catalog.documents import build_documents
from agentic_data.catalog.embed import HashingEmbedder
from agentic_data.catalog.index import DenseIndex
from agentic_data.catalog.join_graph import JoinGraph
from agentic_data.catalog.lexical import LexicalIndex, normalize_tokens, quoted_literals
from agentic_data.catalog.retrieval import RetrievalConfig, RetrievalMode, SchemaRetriever, rrf_fuse
from agentic_data.types import Column, Dialect, ForeignKey, SchemaSnapshot, Table


def snap() -> SchemaSnapshot:
    return SchemaSnapshot(
        db_id="shop", dialect=Dialect.SQLITE, schema_id="v1",
        tables=(
            Table(name="customers", columns=(
                Column(name="customer_id", type="INTEGER", pk=True),
                Column(name="region_id", type="INTEGER"),
                Column(name="signup_dt", type="DATE", description="date the customer registered"),
            )),
            Table(name="regions", columns=(
                Column(name="region_id", type="INTEGER", pk=True),
                Column(name="region_name", type="TEXT", description="sales territory name"),
            )),
            Table(name="orders", columns=(
                Column(name="order_id", type="INTEGER", pk=True),
                Column(name="customer_id", type="INTEGER"),
                Column(name="net_amt", type="NUMERIC", description="order total after discount"),
                Column(name="ord_dt", type="DATE", description="order date"),
            )),
            Table(name="order_items", columns=(
                Column(name="order_id", type="INTEGER"),
                Column(name="product_id", type="INTEGER"),
                Column(name="qty", type="INTEGER", description="quantity of units"),
            )),
            Table(name="products", columns=(
                Column(name="product_id", type="INTEGER", pk=True),
                Column(name="Product Category", type="TEXT", description="merchandise category"),
            )),
            Table(name="audit_log", columns=(Column(name="entry", type="TEXT"),)),
        ),
        foreign_keys=(
            ForeignKey(table="customers", columns=("region_id",), ref_table="regions", ref_columns=("region_id",)),
            ForeignKey(table="orders", columns=("customer_id",), ref_table="customers", ref_columns=("customer_id",)),
            ForeignKey(table="order_items", columns=("order_id",), ref_table="orders", ref_columns=("order_id",)),
            ForeignKey(table="order_items", columns=("product_id",), ref_table="products", ref_columns=("product_id",)),
        ),
    )


def test_documents_cover_tables_and_columns():
    docs = build_documents(snap())
    ids = {d.doc_id for d in docs}
    assert "orders" in ids and "orders.net_amt" in ids and "products.Product Category" in ids
    assert next(d for d in docs if d.doc_id == "orders.customer_id").fk == "customers.customer_id"


def test_dense_index_exact_search_and_persistence(tmp_path):
    docs = build_documents(snap())
    emb = HashingEmbedder()
    idx = DenseIndex.build(docs, emb)
    res = idx.search(emb.encode(["quantity of units sold"])[0], 3)
    assert res[0][0].doc_id == "order_items.qty"
    idx.save(tmp_path)
    loaded = DenseIndex.load(tmp_path, "shop", "v1", emb.name)
    assert loaded is not None and loaded.index.ntotal == len(docs)
    # stale schema id or tampered file -> refuse to load
    assert DenseIndex.load(tmp_path, "shop", "v2", emb.name) is None
    with open(tmp_path / "shop.faiss", "ab") as f:
        f.write(b"x")
    assert DenseIndex.load(tmp_path, "shop", "v1", emb.name) is None


def test_lexical_exact_identifier_and_quoted():
    lex = LexicalIndex(build_documents(snap()))
    top = lex.search("total net_amt by region", 3)
    assert top[0][0].doc_id == "orders.net_amt"
    assert quoted_literals('sum of "Product Category" for \'West\'') == ["Product Category", "West"]
    top = lex.search('break down by "Product Category"', 1)
    assert top[0][0].doc_id == "products.Product Category"
    assert "order" in normalize_tokens("Orders")


def test_rrf_rank_from_one_and_deterministic_ties():
    docs = build_documents(snap())
    a, b, c = docs[0], docs[1], docs[2]
    fused = rrf_fuse([[a, b], [b, c]], k=60)
    assert fused[0][0].doc_id == b.doc_id
    assert abs(fused[0][1] - (1 / 62 + 1 / 61)) < 1e-12
    fused2 = rrf_fuse([[a], [c]], k=60)  # tie -> doc_id order
    assert [d.doc_id for d, _ in fused2] == sorted([a.doc_id, c.doc_id])


def test_join_closure_adds_bridge_tables():
    g = JoinGraph(snap())
    tables, unconnected = g.closure(["regions", "products"])
    assert set(tables) >= {"customers", "orders", "order_items"}
    assert unconnected == []
    _, unc = g.closure(["regions", "audit_log"])
    assert unc == [("regions", "audit_log")]


def test_retriever_bridge_join_question():
    r = SchemaRetriever(snap(), HashingEmbedder())
    res = r.retrieve("units sold per sales territory name", RetrievalConfig(mode=RetrievalMode.HYBRID, k=4))
    assert "regions" in res.tables and "order_items" in res.tables
    assert {"orders", "customers"} <= set(res.tables)  # bridges via closure
    assert "order_id" in res.columns["orders"]  # join keys preserved
    assert res.context.tokens > 0 and res.full_schema_tokens >= res.context.tokens


def test_retriever_full_mode_and_token_cap_reports_omissions():
    r = SchemaRetriever(snap(), None)
    res = r.retrieve("anything", RetrievalConfig(mode=RetrievalMode.FULL, token_cap=10_000))
    assert set(res.tables) == set(snap().table_names())
    ctx = render_schema(snap(), token_cap=60)
    assert ctx.truncated and ctx.omitted_tables
    assert "omitted tables" in ctx.text


def test_hashing_embedder_deterministic():
    e = HashingEmbedder()
    assert np.allclose(e.encode(["abc def"]), e.encode(["abc def"]))


def test_glossary_referenced_columns_are_always_shown():
    from agentic_data.types import GlossaryTerm
    base = snap()
    orders = Table(name="orders", columns=(*base.table("orders").columns,
                                           Column(name="status", type="TEXT")))
    s = base.model_copy(update={
        "tables": tuple(orders if t.name == "orders" else t for t in base.tables),
        "glossary": (GlossaryTerm(term="net revenue", definition="Sum of orders.net_amt over orders with "
                                  "status = 'completed'", tables=("orders",),
                                  sql_hint="SUM(orders.net_amt) WHERE orders.status = 'completed'"),)})
    res = SchemaRetriever(s, HashingEmbedder()).retrieve(
        "net revenue per sales territory name", RetrievalConfig(mode=RetrievalMode.HYBRID, k=3))
    assert "status" in res.columns["orders"] and "status TEXT" in res.context.text
