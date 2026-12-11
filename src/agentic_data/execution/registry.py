"""Trusted database registry: fixed database IDs map to controlled paths/DSNs.

Neither users nor the model can supply a path, DSN, schema or tenant. Entries come only from a
config file under operator control (or are registered programmatically by trusted setup code).
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from agentic_data.types import Dialect

_DB_ID_RE = re.compile(r"^[a-z0-9_][a-z0-9_\-]{0,63}$")


@dataclass(frozen=True)
class DatabaseEntry:
    db_id: str
    dialect: Dialect
    # SQLite: absolute path to an immutable fixture copy. Postgres: name of env var holding DSN.
    path: Path | None = None
    dsn_env: str | None = None
    pg_schema: str = "public"
    snapshot_id: str | None = None
    # Optional per-table column allowlists; None = all catalog tables/columns allowed.
    allowed_tables: tuple[str, ...] | None = None
    column_allow: dict[str, tuple[str, ...]] = field(default_factory=dict)
    purpose: str = "demo"  # "demo" | "benchmark"; registries are kept separate per purpose
    glossary_path: Path | None = None
    descriptions_path: Path | None = None
    description: str = ""

    def dsn(self) -> str:
        if not self.dsn_env:
            raise ValueError(f"{self.db_id}: no DSN env var configured")
        value = os.environ.get(self.dsn_env)
        if not value:
            raise RuntimeError(f"{self.db_id}: environment variable {self.dsn_env} is not set")
        return value


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


class DatabaseRegistry:
    def __init__(self, entries: list[DatabaseEntry] | None = None, purpose: str | None = None):
        self._entries: dict[str, DatabaseEntry] = {}
        self.purpose = purpose
        for e in entries or []:
            self.register(e)

    def register(self, entry: DatabaseEntry) -> None:
        if not _DB_ID_RE.match(entry.db_id):
            raise ValueError(f"invalid db_id {entry.db_id!r}")
        if self.purpose and entry.purpose != self.purpose:
            raise ValueError(f"{entry.db_id}: purpose {entry.purpose} not allowed in {self.purpose} registry")
        if entry.dialect == Dialect.SQLITE:
            if entry.path is None or not entry.path.is_absolute():
                raise ValueError(f"{entry.db_id}: sqlite entry requires an absolute path")
        self._entries[entry.db_id] = entry

    def get(self, db_id: str) -> DatabaseEntry:
        try:
            return self._entries[db_id]
        except KeyError:
            raise KeyError(f"unknown database id {db_id!r}") from None

    def __contains__(self, db_id: str) -> bool:
        return db_id in self._entries

    def ids(self) -> list[str]:
        return sorted(self._entries)

    def entries(self) -> list[DatabaseEntry]:
        return [self._entries[k] for k in self.ids()]

    @classmethod
    def from_yaml(cls, path: Path, purpose: str | None = None) -> DatabaseRegistry:
        raw = yaml.safe_load(Path(path).read_text()) or {}
        base = Path(path).resolve().parent
        reg = cls(purpose=purpose)
        for item in raw.get("databases", []):
            p = item.get("path")
            gp = item.get("glossary")
            dp = item.get("descriptions")
            reg.register(
                DatabaseEntry(
                    db_id=item["db_id"],
                    dialect=Dialect(item["dialect"]),
                    path=(base / p).resolve() if p else None,
                    dsn_env=item.get("dsn_env"),
                    pg_schema=item.get("pg_schema", "public"),
                    snapshot_id=item.get("snapshot_id"),
                    allowed_tables=tuple(item["allowed_tables"]) if item.get("allowed_tables") else None,
                    column_allow={k: tuple(v) for k, v in (item.get("column_allow") or {}).items()},
                    purpose=item.get("purpose", "demo"),
                    glossary_path=(base / gp).resolve() if gp else None,
                    descriptions_path=(base / dp).resolve() if dp else None,
                    description=item.get("description", ""),
                )
            )
        return reg
