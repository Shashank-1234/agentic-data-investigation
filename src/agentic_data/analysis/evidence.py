"""Immutable evidence registry: one record per successful query."""

from __future__ import annotations

import threading
from typing import Any

from pydantic import BaseModel, ConfigDict

from agentic_data.types import QueryResult


class EvidenceRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    evidence_id: str  # == query_id
    subquestion: str
    db_id: str
    snapshot_id: str | None
    sql: str
    sql_hash: str
    columns: tuple[str, ...]
    column_types: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]
    row_count: int | None
    truncated: bool
    result_checksum: str | None
    duration_ms: float

    def summary(self, max_rows: int = 15) -> dict[str, Any]:
        """Bounded view for model context."""
        return {"evidence_id": self.evidence_id, "subquestion": self.subquestion,
                "columns": list(self.columns), "rows": [list(r) for r in self.rows[:max_rows]],
                "row_count": self.row_count, "truncated": self.truncated,
                "rows_shown": min(max_rows, len(self.rows))}


class EvidenceRegistry:
    def __init__(self) -> None:
        self._records: dict[str, EvidenceRecord] = {}
        self._lock = threading.Lock()

    def add(self, result: QueryResult, subquestion: str) -> EvidenceRecord:
        if not result.ok:
            raise ValueError("only successful queries become evidence")
        rec = EvidenceRecord(
            evidence_id=result.query_id, subquestion=subquestion, db_id=result.db_id,
            snapshot_id=result.snapshot_id, sql=result.sql, sql_hash=result.sql_hash,
            columns=tuple(result.columns), column_types=tuple(result.column_types),
            rows=tuple(tuple(r) for r in result.rows), row_count=result.row_count,
            truncated=result.truncated, result_checksum=result.result_checksum,
            duration_ms=result.duration_ms,
        )
        with self._lock:
            if rec.evidence_id in self._records:
                raise ValueError("evidence is immutable")
            self._records[rec.evidence_id] = rec
        return rec

    def get(self, evidence_id: str) -> EvidenceRecord | None:
        return self._records.get(evidence_id)

    def all(self) -> list[EvidenceRecord]:
        return list(self._records.values())

    def __contains__(self, evidence_id: str) -> bool:
        return evidence_id in self._records
