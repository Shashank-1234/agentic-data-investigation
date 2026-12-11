"""Model adapters.

One configurable provider behind ``ModelAdapter.generate(messages, schema, budget)``.
``FakeModelAdapter`` is for CI / graph-mechanics tests only and is never a benchmark result:
every response it produces is tagged ``provider="fake"`` and run manifests record it.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


@dataclass
class CallBudget:
    max_output_tokens: int = 4096
    timeout_s: float = 60.0
    sample: int = 0  # >0 asks for an independent sample of an identical request (never a cache replay of sample 0)


@dataclass
class ModelResponse:
    parsed: BaseModel | None
    raw_text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    model_id: str
    provider: str
    stop_reason: str | None = None
    error: str | None = None
    served_by: str | None = None  # model that actually produced the output (fallbacks)
    cost_usd: float | None = None  # actual cost of the (original) billed request
    thinking_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cached: bool = False  # replayed from the paid-response cache (no new spend)
    attempts: int = 1

    @property
    def ok(self) -> bool:
        return self.parsed is not None and self.error is None


class ModelAdapter(Protocol):
    provider: str
    model_id: str

    def generate(self, system: str, messages: list[dict[str, Any]], schema: type[T],
                 budget: CallBudget) -> ModelResponse: ...


@dataclass
class ModelConfig:
    provider: str = "anthropic"
    model_id: str = "claude-opus-5-5"
    effort: str = "medium"
    use_fallbacks: bool = True
    cache_namespace: str = ""  # change to force fresh samples (e.g. variance repeats)

    @classmethod
    def from_env(cls) -> ModelConfig:
        return cls(
            provider=os.environ.get("MODEL_PROVIDER", "anthropic"),
            model_id=os.environ.get("MODEL_ID", "claude-opus-5-5"),
            effort=os.environ.get("MODEL_EFFORT", "medium"),
            use_fallbacks=os.environ.get("MODEL_FALLBACKS", "1") != "0",
            cache_namespace=os.environ.get("MODEL_CACHE_NAMESPACE", ""),
        )

    def manifest(self) -> dict[str, Any]:
        import anthropic

        return {"provider": self.provider, "model_id": self.model_id, "effort": self.effort,
                "fallbacks": "default" if self.use_fallbacks and self.model_id in FALLBACK_MODELS else None,
                "cache_namespace": self.cache_namespace,
                "sdk": f"anthropic-python {anthropic.__version__}"}


# Models that accept the server-side refusal fallback (`fallbacks="default"`). Others (e.g.
# Claude Haiku 5.5) get no fallback parameter.
FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5",
                   "claude-sonnet-5-5"}
RETRYABLE_STATUS = {429, 500, 502, 503, 504, 529}


class AnthropicAdapter:
    """Claude via the official Anthropic SDK with Pydantic structured outputs.

    Every request is guarded by the global spend ledger (``agentic_data.agent.spend``) and
    billed responses are cached so interrupted experiments resume without paying twice.
    """

    provider = "anthropic"

    def __init__(self, config: ModelConfig | None = None, client: Any | None = None,
                 ledger: Any | None = None, cache: Any | None = None, max_attempts: int = 3):
        import anthropic

        self.config = config or ModelConfig.from_env()
        self.model_id = self.config.model_id
        self._anthropic = anthropic
        # SDK-internal retries are disabled: every attempt must pass the spend guard itself.
        self.client = client or anthropic.Anthropic(max_retries=0)
        self._ledger = ledger
        self._cache = cache
        self.max_attempts = max_attempts
        self.run_tag: str | None = None

    @property
    def ledger(self):
        if self._ledger is None:
            from agentic_data.agent.spend import SpendLedger

            self._ledger = SpendLedger()
        return self._ledger

    @property
    def cache(self):
        if self._cache is None:
            from agentic_data.agent.spend import ResponseCache

            self._cache = ResponseCache()
        return self._cache

    def has_credentials(self) -> bool:
        """Whether the SDK can authenticate (API key, auth token or `ant auth login` profile).
        Checked once with a free models.list call and cached."""
        if getattr(self, "_creds_ok", None) is None:
            try:
                self.client.models.list(limit=1)
                self._creds_ok = True
            except Exception:  # noqa: BLE001 - any failure means not usable
                self._creds_ok = False
        return self._creds_ok

    def count_tokens(self, system: str, messages: list[dict[str, Any]], schema: type[BaseModel] | None = None) -> int:
        """Input tokens for a request (free endpoint), padded for the structured-output schema.
        Falls back to a deliberately pessimistic chars/2 estimate if counting fails (spend guard)."""
        schema_pad = (len(json.dumps(schema.model_json_schema())) // 2 + 300) if schema else 0
        n = self.count_tokens_exact(system, messages, retries=0)
        if n is not None:
            return n + schema_pad
        chars = len(system) + sum(len(json.dumps(m.get("content"), default=str)) for m in messages)
        return chars // 2 + schema_pad + 500

    def count_tokens_exact(self, system: str, messages: list[dict[str, Any]], retries: int = 6) -> int | None:
        """Provider token count for measurement: retries transient errors, never estimates (None)."""
        kw: dict[str, Any] = {"system": system} if system else {}
        for attempt in range(retries + 1):
            try:
                r = self.client.messages.count_tokens(model=self.model_id, messages=messages, **kw)
                return int(r.input_tokens)
            except self._anthropic.APIStatusError as e:
                if e.status_code not in RETRYABLE_STATUS:
                    raise  # account/request problems (no credits, auth, bad request) must surface
            except Exception:  # noqa: BLE001 - transient
                pass
            if attempt < retries:
                time.sleep(min(30.0, 2.0 * 2 ** attempt))
        return None

    def _use_fallbacks(self) -> bool:
        return self.config.use_fallbacks and self.model_id in FALLBACK_MODELS

    def generate(self, system: str, messages: list[dict[str, Any]], schema: type[T],
                 budget: CallBudget) -> ModelResponse:
        from agentic_data.agent.spend import BudgetExceeded, request_key

        a = self._anthropic
        t0 = time.monotonic()
        key = request_key({"model": self.model_id, "effort": self.config.effort,
                           "max_tokens": budget.max_output_tokens, "system": system, "messages": messages,
                           "schema": schema.__name__, "schema_json": schema.model_json_schema(),
                           "fallbacks": self._use_fallbacks(), "ns": self.config.cache_namespace,
                           **({"sample": budget.sample} if budget.sample else {})})
        hit = self.cache.get(key)
        if hit is not None:
            self.ledger.log_replay(model_requested=self.model_id, request_hash=key, run_tag=self.run_tag,
                                   original=hit)
            return self._from_body(hit, schema, cached=True)

        kwargs: dict[str, Any] = dict(model=self.model_id, max_tokens=budget.max_output_tokens, system=system,
                                      messages=messages, output_format=schema,
                                      output_config={"effort": self.config.effort}, timeout=budget.timeout_s)
        last_err = "no_attempt"
        for attempt in range(1, self.max_attempts + 1):
            try:
                n_in = self.count_tokens(system, messages, schema)
            except a.APIStatusError as e:  # not sent, not billed
                msg = getattr(e, "message", str(e))
                if "credit balance" in msg.lower():
                    return self._error(t0, "no_credits: account credit balance too low", attempt)
                if isinstance(e, a.AuthenticationError):
                    return self._error(t0, "authentication_error", attempt)
                return self._error(t0, f"count_tokens_error: api_status_{e.status_code}", attempt)
            try:
                worst = self.ledger.pricing.worst_case(self.model_id, n_in, budget.max_output_tokens)
                rid = self.ledger.reserve(self.model_id, worst, self.run_tag)
            except BudgetExceeded as e:
                return self._error(t0, f"spend_cap: {e}", attempt)
            t1 = time.monotonic()

            def settle(cost: float, basis: str, **kw: Any) -> None:
                self.ledger.settle(rid, model_requested=self.model_id, cost_usd=cost, cost_basis=basis,
                                   latency_ms=(time.monotonic() - t1) * 1000, request_hash=key,
                                   run_tag=self.run_tag, **kw)

            try:
                if self._use_fallbacks():
                    resp = self.client.beta.messages.parse(betas=["server-side-fallback-2026-07-01"],
                                                           fallbacks="default", **kwargs)
                else:
                    resp = self.client.messages.parse(**kwargs)
            except a.APITimeoutError:
                settle(worst, "worst_case_unknown", error="timeout")  # may still have been billed
                last_err = "timeout"
                continue
            except a.APIConnectionError:
                settle(worst, "worst_case_unknown", error="connection_error")
                last_err = "connection_error"
                continue
            except a.APIStatusError as e:
                settle(0.0, "api_error_unbilled", error=f"api_status_{e.status_code}")
                if e.status_code in RETRYABLE_STATUS and attempt < self.max_attempts:
                    time.sleep(min(20.0, 2.0 * 2 ** (attempt - 1)))
                    last_err = f"api_status_{e.status_code}"
                    continue
                if isinstance(e, a.AuthenticationError):
                    return self._error(t0, "authentication_error", attempt)
                if isinstance(e, a.BadRequestError):
                    return self._error(t0, f"bad_request: {e.message}", attempt)
                return self._error(t0, "rate_limited" if e.status_code == 429 else f"api_status_{e.status_code}",
                                   attempt)
            except TypeError as e:  # SDK raises TypeError when no credentials can be resolved
                settle(0.0, "not_sent", error="no_credentials")
                if "authentication" in str(e).lower():
                    return self._error(t0, "authentication_error: no API credentials configured", attempt)
                raise

            usage = resp.usage.model_dump(mode="json") if getattr(resp, "usage", None) else {}
            served = getattr(resp, "model", None) or self.model_id
            try:
                cost, basis = self.ledger.pricing.actual(served, usage), "actual_usage"
            except BudgetExceeded:  # served by a model we cannot price: charge the reservation
                cost, basis = worst, "worst_case_unpriced_model"
            settle(cost, basis, usage=usage, model_served=served, stop_reason=resp.stop_reason,
                   provider_request_id=getattr(resp, "_request_id", None))
            parsed = getattr(resp, "parsed_output", None)
            body = {"parsed": parsed.model_dump(mode="json") if parsed is not None else None,
                    "text": "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text"),
                    "usage": usage, "cost_usd": cost, "latency_ms": (time.monotonic() - t1) * 1000,
                    "stop_reason": resp.stop_reason, "model_served": served, "attempts": attempt,
                    "provider_request_id": getattr(resp, "_request_id", None)}
            self.cache.put(key, self.model_id, body)
            return self._from_body(body, schema, cached=False)
        return self._error(t0, last_err, self.max_attempts)

    def _from_body(self, body: dict[str, Any], schema: type[T], cached: bool) -> ModelResponse:
        u = body.get("usage") or {}
        in_tok = int(u.get("input_tokens") or 0) + int(u.get("cache_read_input_tokens") or 0) \
            + int(u.get("cache_creation_input_tokens") or 0)
        common = dict(served_by=body.get("model_served"), cost_usd=body.get("cost_usd"),
                      thinking_tokens=int((u.get("output_tokens_details") or {}).get("thinking_tokens") or 0),
                      cache_read_tokens=int(u.get("cache_read_input_tokens") or 0),
                      cache_write_tokens=int(u.get("cache_creation_input_tokens") or 0),
                      cached=cached, attempts=int(body.get("attempts") or 1))
        out_tok = int(u.get("output_tokens") or 0)
        latency = 0.0 if cached else float(body.get("latency_ms") or 0.0)
        stop = body.get("stop_reason")
        if stop in ("refusal", "max_tokens"):
            return ModelResponse(None, body.get("text", ""), in_tok, out_tok, latency, self.model_id, self.provider,
                                 stop_reason=stop, error=stop, **common)
        parsed = None
        if body.get("parsed") is not None:
            try:
                parsed = schema.model_validate(body["parsed"])
            except ValidationError:
                parsed = None
        return ModelResponse(parsed, body.get("text", ""), in_tok, out_tok, latency, self.model_id, self.provider,
                             stop_reason=stop, error=None if parsed is not None else "unparsed_output", **common)

    def _error(self, t0: float, msg: str, attempts: int = 1) -> ModelResponse:
        return ModelResponse(None, "", 0, 0, (time.monotonic() - t0) * 1000, self.model_id,
                             self.provider, error=msg, attempts=attempts, cost_usd=0.0)


Responder = Callable[[str, list[dict[str, Any]], type[BaseModel]], dict[str, Any] | BaseModel | str]


@dataclass
class FakeModelAdapter:
    """Deterministic scripted model for tests. Never used for reported benchmark numbers."""

    responder: Responder | list[dict[str, Any] | BaseModel | str]
    provider: str = "fake"
    model_id: str = "fake-model"
    calls: list[dict[str, Any]] = field(default_factory=list)
    tokens_per_call: tuple[int, int] = (100, 50)

    def generate(self, system: str, messages: list[dict[str, Any]], schema: type[T],
                 budget: CallBudget) -> ModelResponse:
        self.calls.append({"system": system, "messages": messages, "schema": schema.__name__,
                           "sample": budget.sample})
        if callable(self.responder):
            out = self.responder(system, messages, schema)
        else:
            if not self.responder:
                return ModelResponse(None, "", 0, 0, 0.0, self.model_id, self.provider,
                                     error="script_exhausted")
            out = self.responder.pop(0)
        in_tok, out_tok = self.tokens_per_call
        try:
            if isinstance(out, BaseModel):
                parsed = schema.model_validate(out.model_dump())
            elif isinstance(out, str):
                parsed = schema.model_validate(json.loads(out))
            else:
                parsed = schema.model_validate(out)
        except (ValidationError, json.JSONDecodeError) as e:
            return ModelResponse(None, str(out), in_tok, out_tok, 1.0, self.model_id, self.provider,
                                 error=f"invalid_output: {e.__class__.__name__}")
        return ModelResponse(parsed, parsed.model_dump_json(), in_tok, out_tok, 1.0, self.model_id,
                             self.provider, stop_reason="end_turn", cost_usd=0.0)


def make_adapter(config: ModelConfig | None = None) -> ModelAdapter:
    config = config or ModelConfig.from_env()
    if config.provider == "anthropic":
        return AnthropicAdapter(config)
    raise ValueError(f"unsupported provider {config.provider!r}")
