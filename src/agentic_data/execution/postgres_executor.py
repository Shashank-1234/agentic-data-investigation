"""PostgreSQL read-only runner.

Defense in depth with the AST gate:
  * connects as a dedicated non-owner, non-superuser role with SELECT-only grants (see
    fixtures/commerce/pg_setup.py; verified by tests/test_postgres_security.py)
  * BEGIN READ ONLY; SET LOCAL statement_timeout / lock_timeout / search_path (fixed schema)
  * server-side cursor with streaming row/byte caps; always ROLLBACK; connection discarded
"""

from __future__ import annotations

import datetime as dt
import decimal
import hashlib
import json
import time
from typing import Any

from agentic_data.execution.registry import DatabaseEntry
from agentic_data.types import QueryBudget

_SQLSTATE_MAP = {
    "42P01": "unknown_table",
    "42703": "unknown_column",
    "42702": "unknown_column",  # ambiguous column
    "42601": "parse_error",
    "42804": "type_error",
    "42883": "db_error",  # undefined function / operator (recoverable)
    "57014": "timeout",
    "55P03": "timeout",  # lock_not_available
    "25006": "policy_violation",  # read_only_sql_transaction
    "42501": "policy_violation",  # insufficient_privilege
    # 0A000 feature_not_supported: see _classify (policy only for data-modifying statements)
}
_WRITE_HINT = ("data-modifying", "declare cursor", "read-only", "insert", "update", "delete")


def _classify(state: str, msg: str) -> str:
    if state == "0A000":
        # DECLARE CURSOR rejects data-modifying statements with 0A000; every other unsupported
        # feature (e.g. an expression in ORDER BY of a UNION) is an ordinary, repairable SQL error.
        return "policy_violation" if any(h in msg.lower() for h in _WRITE_HINT) else "db_error"
    cat = _SQLSTATE_MAP.get(state)
    if cat is None:
        cat = "type_error" if state.startswith("22") else "db_error"
    return cat


def _jsonable(v: Any) -> Any:
    if isinstance(v, decimal.Decimal):
        return str(v)  # preserve exact decimal for deterministic verification
    if isinstance(v, (dt.date, dt.datetime, dt.time)):
        return v.isoformat()
    if isinstance(v, (bytes, memoryview)):
        b = bytes(v)
        return {"__bytes__": b[:64].hex(), "len": len(b)}
    return v


def run_postgres(entry: DatabaseEntry, sql: str, budget: QueryBudget) -> dict[str, Any]:
    import psycopg
    from psycopg import sql as psql

    out: dict[str, Any] = {"columns": [], "column_types": [], "rows": [], "row_count": None,
                           "truncated": False, "error_category": "none", "error_message": None}
    start = time.monotonic()
    timeout_ms = max(100, int(budget.timeout_s * 1000))
    try:
        conn = psycopg.connect(entry.dsn(), connect_timeout=5, autocommit=False,
                               application_name="agentic-data-ro")
    except Exception as e:  # noqa: BLE001
        out.update(error_category="internal_error", error_message=f"connect failed: {type(e).__name__}")
        return out
    try:
        with conn.transaction(force_rollback=True):
            cur = conn.cursor()
            cur.execute("SET TRANSACTION READ ONLY")
            cur.execute(psql.SQL("SET LOCAL statement_timeout = {}").format(psql.Literal(timeout_ms)))
            cur.execute("SET LOCAL lock_timeout = 1000")
            cur.execute("SET LOCAL idle_in_transaction_session_timeout = 10000")
            cur.execute(psql.SQL("SET LOCAL search_path = {}").format(psql.Identifier(entry.pg_schema)))
            named = conn.cursor(name="agent_q")
            named.execute(sql)
            if named.description is None:
                out.update(error_category="policy_violation", error_message="statement returned no result set")
                return out
            out["columns"] = [d.name for d in named.description]
            rows: list[list[Any]] = []
            nbytes = 0
            hasher = hashlib.sha256()
            while True:
                batch = named.fetchmany(500)
                if not batch:
                    break
                for r in batch:
                    row = [_jsonable(v) for v in r]
                    enc = json.dumps(row, default=str)
                    nbytes += len(enc)
                    if len(rows) >= budget.max_rows or nbytes > budget.max_bytes:
                        out["truncated"] = True
                        break
                    hasher.update(enc.encode())
                    rows.append(row)
                if out["truncated"]:
                    break
            named.close()
            out["rows"] = rows
            out["row_count"] = None if out["truncated"] else len(rows)
            out["result_checksum"] = None if out["truncated"] else hasher.hexdigest()[:16]
            types = []
            for i, d in enumerate(named.description or []):
                sample = next((r[i] for r in rows if r[i] is not None), None)
                types.append(type(sample).__name__ if sample is not None else "null")
            out["column_types"] = types
    except psycopg.Error as e:
        state = getattr(e, "sqlstate", None) or ""
        msg = " ".join(str(getattr(e.diag, "message_primary", None) or e).split())[:300]
        cat = _classify(state, msg)
        out.update(error_category=cat, error_message=f"{state}: {msg}" if state else msg)
    finally:
        out["duration_ms"] = round((time.monotonic() - start) * 1000, 2)
        conn.close()
    return out
