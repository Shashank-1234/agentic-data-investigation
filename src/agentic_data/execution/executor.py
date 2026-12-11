"""QueryExecutor: owns connections, validation, timeouts, result limits and provenance.

The agent graph can ask it to run SQL but cannot change authorization or policy.
"""

from __future__ import annotations

import json
import subprocess
import sys
import uuid
from typing import Protocol

from agentic_data.execution.policy import SqlPolicy, TablePermission
from agentic_data.execution.registry import DatabaseEntry, DatabaseRegistry
from agentic_data.types import (
    Dialect,
    ErrorCategory,
    QueryBudget,
    QueryResult,
    SchemaSnapshot,
    sql_hash,
)


class QueryExecutor(Protocol):
    def execute(self, db_id: str, sql: str, budget: QueryBudget) -> QueryResult: ...


def build_policy(entry: DatabaseEntry, snapshot: SchemaSnapshot) -> SqlPolicy:
    tables = entry.allowed_tables or tuple(t.name for t in snapshot.tables)
    perms: dict[str, TablePermission] = {}
    for name in tables:
        cols = entry.column_allow.get(name)
        perms[name.lower()] = TablePermission(name, frozenset(cols) if cols else None)
    return SqlPolicy(entry.dialect, snapshot, perms)


class SafeExecutor:
    """Validates with the AST policy, then dispatches to the engine-specific isolated runner."""

    def __init__(self, registry: DatabaseRegistry, snapshots: dict[str, SchemaSnapshot]):
        self.registry = registry
        self.snapshots = snapshots
        self._policies: dict[str, SqlPolicy] = {}

    def policy(self, db_id: str) -> SqlPolicy:
        if db_id not in self._policies:
            self._policies[db_id] = build_policy(self.registry.get(db_id), self.snapshots[db_id])
        return self._policies[db_id]

    def execute(self, db_id: str, sql: str, budget: QueryBudget) -> QueryResult:
        entry = self.registry.get(db_id)
        qid = "q_" + uuid.uuid4().hex[:12]
        snapshot_id = entry.snapshot_id or self.snapshots[db_id].data_snapshot_id
        base = dict(query_id=qid, db_id=db_id, dialect=entry.dialect, sql=sql, sql_hash=sql_hash(sql),
                    snapshot_id=snapshot_id)
        decision = self.policy(db_id).validate(sql)
        if not decision.allowed:
            return QueryResult(**base, error_category=decision.category, error_message=decision.message)
        if entry.dialect == Dialect.SQLITE:
            raw = run_sqlite_isolated(entry, sql, budget)
        else:
            from agentic_data.execution.postgres_executor import run_postgres

            raw = run_postgres(entry, sql, budget)
        return _to_result(base, raw, budget)


def _to_result(base: dict, raw: dict, budget: QueryBudget) -> QueryResult:
    category = ErrorCategory(raw.get("error_category", "none"))
    message = raw.get("error_message")
    if category == ErrorCategory.NONE and raw.get("truncated") and budget.fetch_all:
        category = ErrorCategory.RESULT_LIMIT
        message = f"result exceeded cap ({budget.max_rows} rows / {budget.max_bytes} bytes)"
    return QueryResult(
        **base,
        columns=raw.get("columns", []),
        column_types=raw.get("column_types", []),
        rows=raw.get("rows", []),
        row_count=raw.get("row_count"),
        truncated=bool(raw.get("truncated")),
        duration_ms=float(raw.get("duration_ms", 0.0)),
        error_category=category,
        error_message=message,
        result_checksum=raw.get("result_checksum"),
    )


def run_sqlite_isolated(entry: DatabaseEntry, sql: str, budget: QueryBudget) -> dict:
    assert entry.path is not None
    allowed = list(entry.allowed_tables) if entry.allowed_tables else []
    req = {
        "path": str(entry.path),
        "sql": sql,
        "timeout_s": budget.timeout_s,
        "max_rows": budget.max_rows,
        "max_bytes": budget.max_bytes,
        "allowed_tables": allowed,
        "column_allow": {k: list(v) for k, v in entry.column_allow.items()},
    }
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-m", "agentic_data.execution.sqlite_worker"],
            input=json.dumps(req),
            capture_output=True,
            text=True,
            timeout=budget.timeout_s + 5,
            env={"PATH": "/usr/bin:/bin"},  # no inherited secrets in the worker
        )
    except subprocess.TimeoutExpired:
        return {"error_category": "timeout", "error_message": f"worker exceeded {budget.timeout_s}s"}
    if proc.returncode != 0 or not proc.stdout:
        err = (proc.stderr or "").strip().splitlines()[-1:] or ["worker crashed"]
        cat = "timeout" if proc.returncode in (-24, -9, 152, 137) else "internal_error"
        return {"error_category": cat, "error_message": err[0][:300]}
    return json.loads(proc.stdout)
