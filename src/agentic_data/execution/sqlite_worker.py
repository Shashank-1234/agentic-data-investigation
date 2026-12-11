"""Isolated SQLite query worker.

Run as a separate process (``python -I -m agentic_data.execution.sqlite_worker``). Reads one JSON
request on stdin, writes one JSON response on stdout. Stdlib only so the process stays small.

Engine-level controls (independent of the SQLGlot gate):
  * ``file:...?mode=ro&immutable=1`` URI: no writes, no journal, no locking of the fixture copy.
  * extension loading disabled; defensive mode and untrusted-schema config where available.
  * ``set_authorizer`` allowlist: only SELECT / READ / RECURSIVE and allowlisted functions;
    reads restricted to allowed tables (and optional column allowlists).
  * progress handler enforces a wall-clock deadline; RLIMIT_CPU backs it up.
  * streaming fetch with row and byte caps; overflow marks the result truncated.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import time
from typing import Any

_DENIED_FUNCTIONS = {
    "load_extension", "readfile", "writefile", "edit", "fts3_tokenizer", "random", "randomblob",
}


def _limit_resources(cpu_seconds: int) -> None:
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
        # Address-space limits are not enforced on macOS; best effort elsewhere.
        try:
            resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
        except (ValueError, OSError):
            pass
    except Exception:  # noqa: BLE001
        pass


def _jsonable(v: Any) -> Any:
    if isinstance(v, bytes):
        return {"__bytes__": v[:64].hex(), "len": len(v)}
    return v


def run(req: dict[str, Any]) -> dict[str, Any]:
    path: str = req["path"]
    sql: str = req["sql"]
    timeout_s: float = float(req.get("timeout_s", 5.0))
    max_rows: int = int(req.get("max_rows", 200))
    max_bytes: int = int(req.get("max_bytes", 10 * 1024 * 1024))
    allowed_tables = {t.lower() for t in req.get("allowed_tables") or []}
    column_allow = {k.lower(): {c.lower() for c in v} for k, v in (req.get("column_allow") or {}).items()}

    _limit_resources(int(timeout_s) + 2)
    start = time.monotonic()
    deadline = start + timeout_s
    denied: list[str] = []

    def authorizer(action: int, arg1: Any, arg2: Any, dbname: Any, source: Any) -> int:
        if action == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK
        if action == getattr(sqlite3, "SQLITE_RECURSIVE", -999):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ:
            table = (arg1 or "").lower()
            if dbname is None:
                # Ephemeral relation (CTE / subquery), not a stored table.
                return sqlite3.SQLITE_OK
            if dbname != "main":
                denied.append(f"read from database {dbname}")
                return sqlite3.SQLITE_DENY
            if table.startswith("sqlite_"):
                denied.append(f"system table {arg1}")
                return sqlite3.SQLITE_DENY
            if allowed_tables and table not in allowed_tables:
                denied.append(f"table {arg1}")
                return sqlite3.SQLITE_DENY
            cols = column_allow.get(table)
            if cols is not None and arg2 and arg2.lower() not in cols:
                denied.append(f"column {arg1}.{arg2}")
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION:
            fname = (arg2 or "").lower()
            if fname in _DENIED_FUNCTIONS:
                denied.append(f"function {fname}")
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        denied.append(f"action {action}")
        return sqlite3.SQLITE_DENY

    def progress() -> int:
        return 1 if time.monotonic() > deadline else 0

    out: dict[str, Any] = {"columns": [], "column_types": [], "rows": [], "row_count": None,
                           "truncated": False, "error_category": "none", "error_message": None}
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True, isolation_level=None,
                               check_same_thread=True)
    except sqlite3.Error as e:
        out.update(error_category="internal_error", error_message=f"cannot open fixture: {e}")
        return out
    try:
        try:
            conn.enable_load_extension(False)
        except AttributeError:
            pass
        if hasattr(conn, "setconfig"):
            for name, val in (("SQLITE_DBCONFIG_DEFENSIVE", True),
                              ("SQLITE_DBCONFIG_TRUSTED_SCHEMA", False),
                              ("SQLITE_DBCONFIG_ENABLE_LOAD_EXTENSION", False)):
                const = getattr(sqlite3, name, None)
                if const is not None:
                    try:
                        conn.setconfig(const, val)
                    except sqlite3.Error:
                        pass
        conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
        conn.set_authorizer(authorizer)
        conn.set_progress_handler(progress, 1000)
        cur = conn.execute(sql)
        if cur.description is None:
            out.update(error_category="policy_violation", error_message="statement returned no result set")
            return out
        out["columns"] = [d[0] for d in cur.description]
        rows: list[list[Any]] = []
        nbytes = 0
        hasher = hashlib.sha256()
        while True:
            batch = cur.fetchmany(500)
            if not batch:
                break
            for r in batch:
                row = [_jsonable(v) for v in r]
                enc = json.dumps(row, default=str)
                nbytes += len(enc)
                if len(rows) >= max_rows or nbytes > max_bytes:
                    out["truncated"] = True
                    break
                hasher.update(enc.encode())
                rows.append(row)
            if out["truncated"]:
                break
        out["rows"] = rows
        out["row_count"] = None if out["truncated"] else len(rows)
        out["result_checksum"] = None if out["truncated"] else hasher.hexdigest()[:16]
        types: list[str] = []
        for i in range(len(out["columns"])):
            sample = next((r[i] for r in rows if r[i] is not None), None)
            types.append(type(sample).__name__ if sample is not None else "null")
        out["column_types"] = types
    except sqlite3.DatabaseError as e:
        msg = " ".join(str(e).split())[:300]
        low = msg.lower()
        if denied or "not authorized" in low or "prohibited" in low:
            out.update(error_category="policy_violation",
                       error_message=f"engine denied: {', '.join(sorted(set(denied))) or msg}")
        elif "interrupted" in low:
            out.update(error_category="timeout", error_message=f"query exceeded {timeout_s}s")
        elif "no such table" in low:
            out.update(error_category="unknown_table", error_message=msg)
        elif "no such column" in low or "ambiguous column" in low:
            out.update(error_category="unknown_column", error_message=msg)
        elif "syntax error" in low or "incomplete input" in low:
            out.update(error_category="parse_error", error_message=msg)
        elif "readonly" in low or "read-only" in low:
            out.update(error_category="policy_violation", error_message=msg)
        else:
            out.update(error_category="db_error", error_message=msg)
    finally:
        out["duration_ms"] = round((time.monotonic() - start) * 1000, 2)
        conn.close()
    return out


def main() -> None:
    req = json.loads(sys.stdin.read())
    resp = run(req)
    sys.stdout.write(json.dumps(resp, default=str))


if __name__ == "__main__":
    main()
