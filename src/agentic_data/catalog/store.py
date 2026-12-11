"""Catalog: trusted schema metadata generated offline from explicitly registered databases."""

from __future__ import annotations

import json
from pathlib import Path

from agentic_data.catalog.embed import Embedder
from agentic_data.catalog.introspect import snapshot_for_entry
from agentic_data.catalog.retrieval import RetrievalConfig, RetrievalResult, SchemaRetriever
from agentic_data.execution.registry import DatabaseRegistry
from agentic_data.types import SchemaHit, SchemaSnapshot


class CatalogStore:
    def __init__(self, registry: DatabaseRegistry, cache_dir: Path | None = None,
                 embedder: Embedder | None = None):
        self.registry = registry
        self.cache_dir = cache_dir
        self.embedder = embedder
        self._snapshots: dict[str, SchemaSnapshot] = {}
        self._retrievers: dict[str, SchemaRetriever] = {}

    def schema(self, db_id: str) -> SchemaSnapshot:
        if db_id in self._snapshots:
            return self._snapshots[db_id]
        entry = self.registry.get(db_id)
        snap = None
        cpath = self.cache_dir / "snapshots" / f"{db_id}.json" if self.cache_dir else None
        if cpath and cpath.exists() and entry.snapshot_id:
            cached = SchemaSnapshot.model_validate_json(cpath.read_text())
            if cached.data_snapshot_id == entry.snapshot_id:
                snap = cached
        if snap is None:
            snap = snapshot_for_entry(entry)
            if cpath:
                cpath.parent.mkdir(parents=True, exist_ok=True)
                cpath.write_text(snap.model_dump_json())
        self._snapshots[db_id] = snap
        return snap

    def snapshots(self) -> dict[str, SchemaSnapshot]:
        return {db: self.schema(db) for db in self.registry.ids()}

    def retriever(self, db_id: str) -> SchemaRetriever:
        if db_id not in self._retrievers:
            idx_dir = self.cache_dir / "index" if self.cache_dir else None
            self._retrievers[db_id] = SchemaRetriever(self.schema(db_id), self.embedder, idx_dir)
        return self._retrievers[db_id]

    def retrieve(self, db_id: str, question: str, k: int) -> list[SchemaHit]:
        return self.retriever(db_id).retrieve(question, RetrievalConfig(k=k)).hits

    def retrieve_context(self, db_id: str, question: str, config: RetrievalConfig,
                         evidence: str | None = None) -> RetrievalResult:
        return self.retriever(db_id).retrieve(question, config, evidence)

    def summary(self) -> list[dict]:
        out = []
        for db in self.registry.ids():
            e = self.registry.get(db)
            s = self.schema(db)
            out.append({"db_id": db, "dialect": e.dialect.value, "description": e.description,
                        "tables": [{"name": t.name, "description": t.description,
                                    "columns": [c.name for c in t.columns]} for t in s.tables],
                        "schema_id": s.schema_id, "snapshot_id": s.data_snapshot_id})
        return out

    def dump_manifest(self) -> str:
        return json.dumps({db: {"schema_id": s.schema_id, "snapshot": s.data_snapshot_id}
                           for db, s in self._snapshots.items()}, sort_keys=True)
