"""Application run store (SQLite), separate from every queried target database."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


class RunStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, db_id TEXT NOT NULL,
                    question TEXT NOT NULL, mode TEXT NOT NULL, status TEXT NOT NULL,
                    parent_run_id TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL,
                    report TEXT, tokens INTEGER DEFAULT 0, cost_usd REAL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS events (
                    run_id TEXT NOT NULL, seq INTEGER NOT NULL, event TEXT NOT NULL,
                    PRIMARY KEY (run_id, seq));
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY, created_at REAL NOT NULL);
                """
            )
            self._conn.commit()

    def create_session(self, session_id: str) -> None:
        with self._lock:
            self._conn.execute("INSERT INTO sessions VALUES (?, ?)", (session_id, time.time()))
            self._conn.commit()

    def session_exists(self, session_id: str) -> bool:
        with self._lock:
            return self._conn.execute("SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)).fetchone() is not None

    def create_run(self, run_id: str, session_id: str, db_id: str, question: str, mode: str,
                   parent_run_id: str | None) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO runs (run_id, session_id, db_id, question, mode, status, parent_run_id, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, 'queued', ?, ?, ?)", (run_id, session_id, db_id, question, mode, parent_run_id, now, now))
            self._conn.commit()

    def update_run(self, run_id: str, status: str, report: dict[str, Any] | None = None,
                   tokens: int = 0, cost_usd: float = 0.0) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE runs SET status = ?, report = COALESCE(?, report), tokens = tokens + ?, "
                "cost_usd = cost_usd + ?, updated_at = ? WHERE run_id = ?",
                (status, json.dumps(report, default=str) if report is not None else None, tokens, cost_usd,
                 time.time(), run_id))
            self._conn.commit()

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            cur = self._conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,))
            row = cur.fetchone()
            if row is None:
                return None
            cols = [d[0] for d in cur.description]
        out = dict(zip(cols, row))
        out["report"] = json.loads(out["report"]) if out["report"] else None
        return out

    def add_event(self, run_id: str, event: dict[str, Any]) -> int:
        with self._lock:
            seq = self._conn.execute("SELECT COALESCE(MAX(seq), 0) + 1 FROM events WHERE run_id = ?", (run_id,)).fetchone()[0]
            self._conn.execute("INSERT INTO events VALUES (?, ?, ?)", (run_id, seq, json.dumps(event, default=str)))
            self._conn.commit()
        return seq

    def events_after(self, run_id: str, seq: int) -> list[tuple[int, dict[str, Any]]]:
        with self._lock:
            rows = self._conn.execute("SELECT seq, event FROM events WHERE run_id = ? AND seq > ? ORDER BY seq",
                                      (run_id, seq)).fetchall()
        return [(s, json.loads(e)) for s, e in rows]

    def session_usage(self, session_id: str, since: float) -> tuple[int, int, float]:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(tokens), 0), COALESCE(SUM(cost_usd), 0) FROM runs "
                "WHERE session_id = ? AND created_at >= ?", (session_id, since)).fetchone()
        return int(row[0]), int(row[1]), float(row[2])
