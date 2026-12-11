"""Schema retrieval: dense (FAISS), lexical, hybrid RRF, FK closure and token-capped context.

Retrieval is restricted to a single database's authorized catalog. No gold SQL, held-out
questions or answers are ever part of the corpus.
"""

from __future__ import annotations

import re

import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from agentic_data.catalog.context import SchemaContext, TokenCounter, render_schema
from agentic_data.catalog.documents import CatalogDoc, build_documents
from agentic_data.catalog.embed import Embedder
from agentic_data.catalog.glossary import match_terms
from agentic_data.catalog.index import DenseIndex
from agentic_data.catalog.join_graph import JoinGraph
from agentic_data.catalog.lexical import LexicalIndex
from agentic_data.types import SchemaHit, SchemaSnapshot

_GLOSSARY_COL = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\b")


class RetrievalMode(str, Enum):
    FULL = "full"
    DENSE = "dense"
    LEXICAL = "lexical"
    HYBRID = "hybrid"


@dataclass
class RetrievalConfig:
    mode: RetrievalMode = RetrievalMode.HYBRID
    k: int = 12
    rrf_k: int = 60
    token_cap: int = 4000
    closure: bool = True
    max_closure_hops: int = 4
    max_bridge_tables: int = 4
    neighbor_columns: int = 3  # extra leading columns per promoted table for context
    widen_factor: int = 2


@dataclass
class RetrievalResult:
    context: SchemaContext
    hits: list[SchemaHit]
    pre_closure_tables: list[str]
    tables: list[str]
    columns: dict[str, list[str]]
    unconnected_pairs: list[tuple[str, str]] = field(default_factory=list)
    widened: bool = False
    latency_ms: float = 0.0
    full_schema_tokens: int = 0
    limitation: str | None = None


def rrf_fuse(rankings: list[list[CatalogDoc]], k: int = 60) -> list[tuple[CatalogDoc, float]]:
    scores: dict[str, float] = {}
    docs: dict[str, CatalogDoc] = {}
    for ranking in rankings:
        for rank, d in enumerate(ranking, start=1):
            scores[d.doc_id] = scores.get(d.doc_id, 0.0) + 1.0 / (k + rank)
            docs[d.doc_id] = d
    fused = sorted(scores.items(), key=lambda x: (-round(x[1], 9), x[0]))
    return [(docs[i], s) for i, s in fused]


class SchemaRetriever:
    def __init__(self, snapshot: SchemaSnapshot, embedder: Embedder | None,
                 index_dir: Path | None = None, counter: TokenCounter | None = None):
        self.snapshot = snapshot
        self.embedder = embedder
        self.counter = counter
        self.docs = build_documents(snapshot)
        self.lexical = LexicalIndex(self.docs)
        self.graph = JoinGraph(snapshot)
        self.dense: DenseIndex | None = None
        if embedder is not None:
            if index_dir is not None:
                self.dense = DenseIndex.load(index_dir, snapshot.db_id, snapshot.schema_id, embedder.name)
            if self.dense is None:
                self.dense = DenseIndex.build(self.docs, embedder)
                if index_dir is not None:
                    self.dense.save(index_dir)
        self._full_tokens: int | None = None

    def full_schema_tokens(self) -> int:
        if self._full_tokens is None:
            self._full_tokens = render_schema(self.snapshot, counter=self.counter).tokens
        return self._full_tokens

    def _ranked(self, question: str, mode: RetrievalMode, k: int) -> list[tuple[CatalogDoc, float, str]]:
        if mode == RetrievalMode.DENSE:
            if self.dense is None or self.embedder is None:
                raise ValueError("dense retrieval requires an embedder")
            qv = self.embedder.encode([question])[0]
            return [(d, s, "dense") for d, s in self.dense.search(qv, k)]
        if mode == RetrievalMode.LEXICAL:
            return [(d, s, "lexical") for d, s in self.lexical.search(question, k)]
        # hybrid
        dense = []
        if self.dense is not None and self.embedder is not None:
            qv = self.embedder.encode([question])[0]
            dense = [d for d, _ in self.dense.search(qv, k)]
        lex = [d for d, _ in self.lexical.search(question, k)]
        fused = rrf_fuse([dense, lex] if dense else [lex])
        return [(d, s, "hybrid") for d, s in fused[:k]]

    def retrieve(self, question: str, config: RetrievalConfig, evidence: str | None = None) -> RetrievalResult:
        t0 = time.monotonic()
        glossary = match_terms(self.snapshot.glossary, question)
        if config.mode == RetrievalMode.FULL:
            ctx = render_schema(self.snapshot, glossary=glossary or None, token_cap=config.token_cap,
                                counter=self.counter)
            return RetrievalResult(
                context=ctx, hits=[], pre_closure_tables=self.snapshot.table_names(), tables=ctx.tables,
                columns=ctx.columns, latency_ms=(time.monotonic() - t0) * 1000,
                full_schema_tokens=self.full_schema_tokens(),
                limitation=("schema truncated: " + ", ".join(ctx.omitted_tables)) if ctx.omitted_tables else None,
            )
        query = question if not evidence else f"{question}\n{evidence}"
        res = self._select(query, config, config.k, glossary)
        if res.limitation and config.widen_factor > 1:
            wider = self._select(query, config, config.k * config.widen_factor, glossary)
            wider.widened = True
            res = wider
        res.latency_ms = (time.monotonic() - t0) * 1000
        res.full_schema_tokens = self.full_schema_tokens()
        return res

    def _select(self, query: str, config: RetrievalConfig, k: int, glossary) -> RetrievalResult:
        ranked = self._ranked(query, config.mode, k)
        hits = [SchemaHit(doc_id=d.doc_id, table=d.table, column=d.column, score=s, source=src)
                for d, s, src in ranked]
        tables: list[str] = []
        cols: dict[str, list[str]] = {}
        for d, _, _ in ranked:
            if d.table not in tables:
                tables.append(d.table)
            if d.column:
                cols.setdefault(d.table, [])
                if d.column not in cols[d.table]:
                    cols[d.table].append(d.column)
        for g in glossary:
            for t in g.tables:
                if self.snapshot.table(t) and t not in tables:
                    tables.append(t)
            # columns an authorized definition depends on (e.g. orders.status) are always shown
            for tname, cname in _GLOSSARY_COL.findall(f"{g.definition} {g.sql_hint or ''}"):
                tbl = self.snapshot.table(tname)
                col = tbl.column(cname) if tbl else None
                if col is None:
                    continue
                if tbl.name not in tables:
                    tables.append(tbl.name)
                cols.setdefault(tbl.name, [])
                if col.name not in cols[tbl.name]:
                    cols[tbl.name].append(col.name)
        pre = list(tables)
        unconnected: list[tuple[str, str]] = []
        if config.closure:
            tables, unconnected = self.graph.closure(tables, config.max_closure_hops, config.max_bridge_tables)
        # Promote: every selected table gets PK/FK columns + a few leading neighbour columns.
        for t in tables:
            tbl = self.snapshot.table(t)
            if tbl is None:
                continue
            chosen = cols.setdefault(t, [])
            keys = {c.name for c in tbl.columns if c.pk}
            for fk in self.snapshot.foreign_keys:
                if fk.table == t:
                    keys.update(fk.columns)
                if fk.ref_table == t:
                    keys.update(fk.ref_columns)
            for c in tbl.columns:
                if c.name in keys and c.name not in chosen:
                    chosen.append(c.name)
            for c in tbl.columns[: config.neighbor_columns]:
                if c.name not in chosen:
                    chosen.append(c.name)
        priority = {t: {c.lower() for c in cs} for t, cs in cols.items()}
        ctx = render_schema(self.snapshot, tables=tables, columns=cols, glossary=glossary or None,
                            token_cap=config.token_cap, counter=self.counter, priority_columns=priority)
        limitation = None
        if ctx.omitted_tables:
            limitation = "context budget omitted tables: " + ", ".join(ctx.omitted_tables)
        elif unconnected and len(tables) > 1:
            limitation = "no known FK path between: " + "; ".join(f"{a}-{b}" for a, b in unconnected[:3])
        return RetrievalResult(context=ctx, hits=hits, pre_closure_tables=pre, tables=ctx.tables,
                               columns=ctx.columns, unconnected_pairs=unconnected, limitation=limitation)
