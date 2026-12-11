"""Redacted JSONL run traces (spans/events with timing, cost and result IDs; no secrets/raw PII)."""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

_REDACTIONS = [
    (re.compile(r"sk-ant-[A-Za-z0-9_\-]{8,}"), "[redacted-api-key]"),
    (re.compile(r"(postgres(?:ql)?://[^:/\s]+:)[^@\s]+@"), r"\1[redacted]@"),
    (re.compile(r"(?i)(password|passwd|pwd|secret|token)\s*[=:]\s*\S+"), r"\1=[redacted]"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[redacted-email]"),
]


def redact(value: Any) -> Any:
    if isinstance(value, str):
        for pat, rep in _REDACTIONS:
            value = pat.sub(rep, value)
        return value
    if isinstance(value, dict):
        return {k: redact(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    return value


class TraceWriter:
    def __init__(self, directory: Path):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, run_id: str, event: dict[str, Any]) -> None:
        safe = redact(event)
        line = json.dumps(safe, default=str)
        with self._lock, open(self.directory / f"{run_id}.jsonl", "a") as f:
            f.write(line + "\n")
