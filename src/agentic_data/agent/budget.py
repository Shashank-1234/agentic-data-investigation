"""Run budgets with atomic reservation and restart-safe deadlines.

Persisted state stores a wall-clock expiry plus consumed counters. A process-local monotonic
deadline is reconstructed on load from the remaining wall time and never restored verbatim, so a
resumed run never gains a fresh budget.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any


class BudgetExhausted(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass
class BudgetLimits:
    max_model_calls: int = 3  # 1 generation + 2 repairs
    max_queries: int = 3
    max_tokens: int = 12_000
    wall_s: float = 30.0
    db_timeout_s: float = 5.0
    max_cost_usd: float | None = None


@dataclass
class RunBudget:
    limits: BudgetLimits
    model_calls: int = 0
    queries: int = 0
    tokens: int = 0
    cost_usd: float = 0.0
    expires_at_wall: float = 0.0
    _deadline_mono: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @classmethod
    def start(cls, limits: BudgetLimits) -> RunBudget:
        b = cls(limits=limits)
        b.expires_at_wall = time.time() + limits.wall_s
        b._deadline_mono = time.monotonic() + limits.wall_s
        return b

    # ------------------------------------------------------------- queries
    def remaining_s(self) -> float:
        return max(0.0, self._deadline_mono - time.monotonic())

    def remaining_tokens(self) -> int:
        return max(0, self.limits.max_tokens - self.tokens)

    def exhausted_reason(self) -> str | None:
        if self.remaining_s() <= 0:
            return "wall_clock"
        if self.tokens >= self.limits.max_tokens:
            return "tokens"
        if self.limits.max_cost_usd is not None and self.cost_usd >= self.limits.max_cost_usd:
            return "cost"
        return None

    # --------------------------------------------------------- reservations
    def reserve_model_call(self) -> None:
        with self._lock:
            reason = self.exhausted_reason()
            if reason:
                raise BudgetExhausted(reason)
            if self.model_calls >= self.limits.max_model_calls:
                raise BudgetExhausted("model_calls")
            self.model_calls += 1

    def reserve_query(self) -> None:
        with self._lock:
            reason = self.exhausted_reason()
            if reason:
                raise BudgetExhausted(reason)
            if self.queries >= self.limits.max_queries:
                raise BudgetExhausted("queries")
            self.queries += 1

    def record_tokens(self, n_in: int, n_out: int, cost_usd: float = 0.0) -> None:
        with self._lock:
            self.tokens += n_in + n_out
            self.cost_usd += cost_usd

    def db_timeout(self) -> float:
        return max(0.1, min(self.limits.db_timeout_s, self.remaining_s()))

    # ---------------------------------------------------------- persistence
    def to_state(self) -> dict[str, Any]:
        return {"model_calls": self.model_calls, "queries": self.queries, "tokens": self.tokens,
                "cost_usd": self.cost_usd, "expires_at_wall": self.expires_at_wall,
                "limits": self.limits.__dict__.copy()}

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> RunBudget:
        limits = BudgetLimits(**state["limits"])
        b = cls(limits=limits, model_calls=state["model_calls"], queries=state["queries"],
                tokens=state["tokens"], cost_usd=state.get("cost_usd", 0.0),
                expires_at_wall=state["expires_at_wall"])
        b._deadline_mono = time.monotonic() + max(0.0, b.expires_at_wall - time.time())
        return b
