"""Global USD spend guard, per-request usage ledger and paid-response cache.

Every paid model request in every process goes through one SQLite ledger:

  1. Before the call: a conservative worst-case cost (exact input count from the free
     count_tokens endpoint, x1.10 margin, priced at the higher of input / 5-minute cache-write
     rates, plus ``max_tokens`` at the output rate, long-context tier if applicable) is
     *reserved* in an IMMEDIATE transaction. If settled spend + open reservations + this
     reservation would exceed the cap, the call is refused (``BudgetExceeded``).
  2. After the call: the reservation is replaced by a request row with actual usage and cost.
     Errors returned by the API are recorded at zero cost; timeouts / dropped connections after
     sending are charged at the reserved worst case (the provider may still bill them).
  3. A process that dies between reserve and settle leaves an open reservation that keeps
     counting against the cap until ``settle_stale`` converts it to a worst-case charge.

The cap lives in the ledger itself (``set_cap``), so it is shared by every run and survives
restarts. With no cap set, paid calls are refused (fail closed).

Successful (billed) responses are stored in a response cache keyed by the full request, so an
interrupted experiment replays them for free; replays are logged with ``cached_replay=1`` and
zero cost, and carry the original request's cost for per-question reporting.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LEDGER = ROOT / "runs/spend/ledger.sqlite"
DEFAULT_PRICING = ROOT / "benchmarks/manifests/pricing.yaml"
INPUT_MARGIN = 1.10
INPUT_PAD_TOKENS = 64
STALE_AFTER_S = 3600


class BudgetExceeded(RuntimeError):
    pass


# ----------------------------------------------------------------------------- pricing
RATE_KEYS = ("input", "output", "cache_write_5m", "cache_write_1h", "cache_read")


@dataclass(frozen=True)
class Rates:
    input: float
    output: float
    cache_write_5m: float
    cache_write_1h: float
    cache_read: float


@dataclass(frozen=True)
class ModelPricing:
    base: Rates
    long: Rates | None
    long_context_threshold: int | None

    def rates(self, prompt_tokens: int) -> Rates:
        if self.long and self.long_context_threshold and prompt_tokens > self.long_context_threshold:
            return self.long
        return self.base


class Pricing:
    def __init__(self, path: Path = DEFAULT_PRICING):
        doc = yaml.safe_load(Path(path).read_text())
        self.source = doc.get("source")
        self.models: dict[str, ModelPricing] = {}
        for mid, spec in doc.get("models", {}).items():
            base = spec.get("base")
            if not base or any(k not in base for k in RATE_KEYS):
                continue  # incomplete pricing: the guard refuses this model
            long = spec.get("long")
            self.models[mid] = ModelPricing(
                Rates(**{k: float(base[k]) for k in RATE_KEYS}),
                Rates(**{k: float(long[k]) for k in RATE_KEYS}) if long else None,
                spec.get("long_context_threshold"))

    def get(self, model_id: str) -> ModelPricing:
        if model_id not in self.models:
            raise BudgetExceeded(f"no complete verified pricing for {model_id!r}; refusing paid call")
        return self.models[model_id]

    def worst_case(self, model_id: str, input_tokens: int, max_tokens: int) -> float:
        p = self.get(model_id)
        n_in = int(input_tokens * INPUT_MARGIN) + INPUT_PAD_TOKENS
        r = p.rates(n_in)
        if p.long:  # if the margin could cross the tier boundary, price at the long tier
            r = p.long if n_in > (p.long_context_threshold or 0) * 0.9 else r
        in_rate = max(r.input, r.cache_write_5m)
        return (n_in * in_rate + max_tokens * r.output) / 1_000_000

    def actual(self, model_id: str, usage: dict[str, Any]) -> float:
        p = self.get(model_id)
        inp = int(usage.get("input_tokens") or 0)
        cr = int(usage.get("cache_read_input_tokens") or 0)
        cw = int(usage.get("cache_creation_input_tokens") or 0)
        out = int(usage.get("output_tokens") or 0)
        r = p.rates(inp + cr + cw)
        detail = usage.get("cache_creation") or {}
        cw5 = int(detail.get("ephemeral_5m_input_tokens") or 0)
        cw1 = int(detail.get("ephemeral_1h_input_tokens") or 0)
        unknown_cw = max(0, cw - cw5 - cw1)  # no breakdown: price at the dearer 1h rate
        cost = (inp * r.input + cr * r.cache_read + cw5 * r.cache_write_5m
                + (cw1 + unknown_cw) * r.cache_write_1h + out * r.output)
        return cost / 1_000_000


# ----------------------------------------------------------------------------- ledger
SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS reservations (
  id TEXT PRIMARY KEY, created REAL NOT NULL, model TEXT NOT NULL, worst_usd REAL NOT NULL,
  run_tag TEXT, pid INTEGER);
CREATE TABLE IF NOT EXISTS requests (
  id TEXT PRIMARY KEY, ts REAL NOT NULL, run_tag TEXT, model_requested TEXT NOT NULL,
  model_served TEXT, input_tokens INTEGER, cache_creation_input_tokens INTEGER,
  cache_read_input_tokens INTEGER, output_tokens INTEGER, thinking_tokens INTEGER,
  cost_usd REAL NOT NULL, worst_usd REAL, cost_basis TEXT NOT NULL, latency_ms REAL,
  stop_reason TEXT, error TEXT, request_hash TEXT, provider_request_id TEXT,
  cached_replay INTEGER NOT NULL DEFAULT 0, usage_json TEXT);
CREATE INDEX IF NOT EXISTS requests_run ON requests(run_tag);
"""


class SpendLedger:
    def __init__(self, path: Path | str | None = None, pricing: Pricing | None = None):
        self.path = Path(path or os.environ.get("SPEND_LEDGER") or DEFAULT_LEDGER)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.pricing = pricing or Pricing()
        self._local = threading.local()
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=30, isolation_level=None)
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA busy_timeout=30000")
            self._local.conn = c
        return c

    # -- cap ------------------------------------------------------------------
    def set_cap(self, usd: float) -> None:
        if usd < 0:
            raise ValueError("cap must be >= 0")
        c = self._conn()
        c.execute("INSERT INTO meta(key, value) VALUES ('cap_usd', ?) "
                  "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (repr(float(usd)),))

    def cap(self) -> float | None:
        row = self._conn().execute("SELECT value FROM meta WHERE key='cap_usd'").fetchone()
        return float(row[0]) if row else None

    # -- totals ---------------------------------------------------------------
    def spent(self, run_tag: str | None = None) -> float:
        q = "SELECT COALESCE(SUM(cost_usd), 0) FROM requests WHERE cached_replay=0"
        args: tuple = ()
        if run_tag is not None:
            q += " AND run_tag=?"
            args = (run_tag,)
        return float(self._conn().execute(q, args).fetchone()[0])

    def reserved(self) -> float:
        return float(self._conn().execute("SELECT COALESCE(SUM(worst_usd), 0) FROM reservations").fetchone()[0])

    def remaining(self) -> float | None:
        cap = self.cap()
        return None if cap is None else cap - self.spent() - self.reserved()

    # -- reserve / settle -----------------------------------------------------
    def reserve(self, model_id: str, worst_usd: float, run_tag: str | None = None) -> str:
        rid = uuid.uuid4().hex
        c = self._conn()
        c.execute("BEGIN IMMEDIATE")
        try:
            row = c.execute("SELECT value FROM meta WHERE key='cap_usd'").fetchone()
            if row is None:
                raise BudgetExceeded("no spend cap set in ledger; refusing paid call (set one with "
                                     "`python -m agentic_data.agent.spend --set-cap USD`)")
            cap = float(row[0])
            spent = c.execute("SELECT COALESCE(SUM(cost_usd),0) FROM requests WHERE cached_replay=0").fetchone()[0]
            held = c.execute("SELECT COALESCE(SUM(worst_usd),0) FROM reservations").fetchone()[0]
            if spent + held + worst_usd > cap:
                raise BudgetExceeded(f"cap ${cap:.4f} would be exceeded: spent ${spent:.6f} + reserved "
                                     f"${held:.6f} + this call worst case ${worst_usd:.6f}")
            c.execute("INSERT INTO reservations(id, created, model, worst_usd, run_tag, pid) VALUES (?,?,?,?,?,?)",
                      (rid, time.time(), model_id, worst_usd, run_tag, os.getpid()))
            c.execute("COMMIT")
        except BaseException:
            c.execute("ROLLBACK")
            raise
        return rid

    def settle(self, rid: str, *, model_requested: str, cost_usd: float, cost_basis: str,
               usage: dict[str, Any] | None = None, model_served: str | None = None,
               latency_ms: float | None = None, stop_reason: str | None = None,
               error: str | None = None, request_hash: str | None = None,
               provider_request_id: str | None = None, run_tag: str | None = None) -> None:
        u = usage or {}
        c = self._conn()
        c.execute("BEGIN IMMEDIATE")
        try:
            row = c.execute("SELECT worst_usd, run_tag FROM reservations WHERE id=?", (rid,)).fetchone()
            worst = row[0] if row else None
            c.execute("DELETE FROM reservations WHERE id=?", (rid,))
            c.execute(
                "INSERT INTO requests(id, ts, run_tag, model_requested, model_served, input_tokens, "
                "cache_creation_input_tokens, cache_read_input_tokens, output_tokens, thinking_tokens, "
                "cost_usd, worst_usd, cost_basis, latency_ms, stop_reason, error, request_hash, "
                "provider_request_id, cached_replay, usage_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0,?)",
                (rid, time.time(), run_tag if run_tag is not None else (row[1] if row else None),
                 model_requested, model_served, u.get("input_tokens"), u.get("cache_creation_input_tokens"),
                 u.get("cache_read_input_tokens"), u.get("output_tokens"),
                 (u.get("output_tokens_details") or {}).get("thinking_tokens"), cost_usd, worst, cost_basis,
                 latency_ms, stop_reason, error, request_hash, provider_request_id,
                 json.dumps(u, default=str) if u else None))
            c.execute("COMMIT")
        except BaseException:
            c.execute("ROLLBACK")
            raise

    def log_replay(self, *, model_requested: str, request_hash: str, run_tag: str | None,
                   original: dict[str, Any]) -> None:
        self._conn().execute(
            "INSERT INTO requests(id, ts, run_tag, model_requested, model_served, input_tokens, "
            "cache_creation_input_tokens, cache_read_input_tokens, output_tokens, thinking_tokens, cost_usd, "
            "worst_usd, cost_basis, latency_ms, stop_reason, error, request_hash, provider_request_id, "
            "cached_replay, usage_json) VALUES (?,?,?,?,?,?,?,?,?,?,0,NULL,'cache_replay',0,?,NULL,?,?,1,NULL)",
            (uuid.uuid4().hex, time.time(), run_tag, model_requested, original.get("model_served"),
             original["usage"].get("input_tokens"), original["usage"].get("cache_creation_input_tokens"),
             original["usage"].get("cache_read_input_tokens"), original["usage"].get("output_tokens"),
             (original["usage"].get("output_tokens_details") or {}).get("thinking_tokens"),
             original.get("stop_reason"), request_hash, original.get("provider_request_id")))

    def settle_stale(self, older_than_s: float = STALE_AFTER_S) -> int:
        """Charge abandoned reservations at their worst case (the request may have been billed)."""
        c = self._conn()
        rows = c.execute("SELECT id, model, worst_usd, run_tag FROM reservations WHERE created < ?",
                         (time.time() - older_than_s,)).fetchall()
        for rid, model, worst, tag in rows:
            self.settle(rid, model_requested=model, cost_usd=worst, cost_basis="worst_case_unsettled",
                        error="reservation abandoned", run_tag=tag)
        return len(rows)

    def report(self, run_tag: str | None = None) -> dict[str, Any]:
        where, args = ("WHERE run_tag=?", (run_tag,)) if run_tag else ("", ())
        c = self._conn()
        agg = c.execute(
            f"SELECT COUNT(*), SUM(cached_replay), SUM(CASE WHEN cached_replay=0 THEN cost_usd ELSE 0 END), "
            f"SUM(CASE WHEN cached_replay=0 THEN input_tokens ELSE 0 END), "
            f"SUM(CASE WHEN cached_replay=0 THEN output_tokens ELSE 0 END), "
            f"SUM(CASE WHEN cached_replay=0 THEN thinking_tokens ELSE 0 END), "
            f"SUM(CASE WHEN cached_replay=0 THEN cache_read_input_tokens ELSE 0 END), "
            f"SUM(CASE WHEN cached_replay=0 THEN cache_creation_input_tokens ELSE 0 END), "
            f"SUM(CASE WHEN error IS NOT NULL THEN 1 ELSE 0 END) FROM requests {where}", args).fetchone()
        models = [r[0] for r in c.execute(f"SELECT DISTINCT model_served FROM requests {where}", args)]
        return {"ledger": str(self.path), "cap_usd": self.cap(), "spent_usd_total": round(self.spent(), 6),
                "reserved_usd_open": round(self.reserved(), 6), "remaining_usd": self.remaining(),
                "scope": run_tag or "all", "requests": agg[0], "cache_replays": agg[1] or 0,
                "spent_usd_scope": round(agg[2] or 0.0, 6), "input_tokens": agg[3] or 0,
                "output_tokens": agg[4] or 0, "thinking_tokens": agg[5] or 0,
                "cache_read_input_tokens": agg[6] or 0, "cache_creation_input_tokens": agg[7] or 0,
                "error_rows": agg[8] or 0, "models_served": [m for m in models if m],
                "pricing_source": self.pricing.source}


# ----------------------------------------------------------------------------- response cache
def request_key(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


class ResponseCache:
    def __init__(self, path: Path | str | None = None):
        default = Path(os.environ.get("SPEND_LEDGER") or DEFAULT_LEDGER).with_name("responses.sqlite")
        self.path = Path(path or os.environ.get("RESPONSE_CACHE") or default)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._conn().execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, created REAL, "
                             "model TEXT, body TEXT NOT NULL)")

    def _conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=30, isolation_level=None)
            c.execute("PRAGMA journal_mode=WAL")
            self._local.conn = c
        return c

    def get(self, key: str) -> dict[str, Any] | None:
        row = self._conn().execute("SELECT body FROM responses WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, model: str, body: dict[str, Any]) -> None:
        self._conn().execute("INSERT OR REPLACE INTO responses(key, created, model, body) VALUES (?,?,?,?)",
                             (key, time.time(), model, json.dumps(body, default=str)))


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Inspect or configure the global spend ledger")
    ap.add_argument("--set-cap", type=float, default=None)
    ap.add_argument("--run-tag", default=None)
    ap.add_argument("--settle-stale", action="store_true")
    args = ap.parse_args()
    led = SpendLedger()
    if args.set_cap is not None:
        led.set_cap(args.set_cap)
    if args.settle_stale:
        print(f"settled {led.settle_stale()} stale reservations at worst case")
    print(json.dumps(led.report(args.run_tag), indent=1))


if __name__ == "__main__":
    main()
