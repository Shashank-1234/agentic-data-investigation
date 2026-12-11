"""Shared typed records for the control plane (catalog) and data plane (executor)."""

from __future__ import annotations

import hashlib
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Dialect(str, Enum):
    SQLITE = "sqlite"
    POSTGRES = "postgres"


class ErrorCategory(str, Enum):
    NONE = "none"
    PARSE = "parse_error"
    POLICY = "policy_violation"
    UNKNOWN_TABLE = "unknown_table"
    UNKNOWN_COLUMN = "unknown_column"
    UNKNOWN_FUNCTION = "unknown_function"  # not on the allowlist (still rejected, but repairable)
    TYPE = "type_error"
    TIMEOUT = "timeout"
    RESULT_LIMIT = "result_limit"
    DB_ERROR = "db_error"
    INTERNAL = "internal_error"

    @property
    def recoverable(self) -> bool:
        """Errors a bounded repair step may attempt to fix. Policy violations never are."""
        return self in {
            ErrorCategory.PARSE,
            ErrorCategory.UNKNOWN_TABLE,
            ErrorCategory.UNKNOWN_COLUMN,
            ErrorCategory.UNKNOWN_FUNCTION,
            ErrorCategory.TYPE,
            ErrorCategory.DB_ERROR,
        }


class Column(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    type: str
    nullable: bool = True
    pk: bool = False
    description: str | None = None


class ForeignKey(BaseModel):
    model_config = ConfigDict(frozen=True)

    table: str
    columns: tuple[str, ...]
    ref_table: str
    ref_columns: tuple[str, ...]
    inferred: bool = False  # True when not declared in DDL; never treated as verified


class Table(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    columns: tuple[Column, ...]
    description: str | None = None
    row_count: int | None = None

    def column(self, name: str) -> Column | None:
        lname = name.lower()
        for c in self.columns:
            if c.name.lower() == lname:
                return c
        return None


class GlossaryTerm(BaseModel):
    model_config = ConfigDict(frozen=True)

    term: str
    definition: str
    synonyms: tuple[str, ...] = ()
    tables: tuple[str, ...] = ()
    sql_hint: str | None = None


class SchemaSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True)

    db_id: str
    dialect: Dialect
    schema_id: str
    tables: tuple[Table, ...]
    foreign_keys: tuple[ForeignKey, ...] = ()
    glossary: tuple[GlossaryTerm, ...] = ()
    data_snapshot_id: str | None = None

    def table(self, name: str) -> Table | None:
        lname = name.lower()
        for t in self.tables:
            if t.name.lower() == lname:
                return t
        return None

    def table_names(self) -> list[str]:
        return [t.name for t in self.tables]

    def fingerprint(self) -> str:
        payload = self.model_dump_json(exclude={"data_snapshot_id"})
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


class SchemaHit(BaseModel):
    doc_id: str
    table: str
    column: str | None = None
    score: float
    source: str  # "dense" | "lexical" | "hybrid" | "closure"


class QueryBudget(BaseModel):
    timeout_s: float = 5.0
    max_rows: int = 200
    max_bytes: int = 10 * 1024 * 1024
    # When true (official evaluation) we never append LIMIT; overflow marks the result incomplete.
    fetch_all: bool = False


class QueryResult(BaseModel):
    query_id: str
    db_id: str
    dialect: Dialect
    sql: str
    sql_hash: str
    columns: list[str] = Field(default_factory=list)
    column_types: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)
    row_count: int | None = None  # None means unknown (e.g. truncated stream)
    truncated: bool = False
    duration_ms: float = 0.0
    error_category: ErrorCategory = ErrorCategory.NONE
    error_message: str | None = None
    snapshot_id: str | None = None
    result_checksum: str | None = None

    @property
    def ok(self) -> bool:
        return self.error_category == ErrorCategory.NONE


def sql_hash(sql: str) -> str:
    return hashlib.sha256(sql.strip().encode()).hexdigest()[:16]
