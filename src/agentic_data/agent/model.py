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

    @classmethod
    def from_env(cls) -> ModelConfig:
        return cls(
            provider=os.environ.get("MODEL_PROVIDER", "anthropic"),
            model_id=os.environ.get("MODEL_ID", "claude-opus-5-5"),
            effort=os.environ.get("MODEL_EFFORT", "medium"),
            use_fallbacks=os.environ.get("MODEL_FALLBACKS", "1") != "0",
        )

    def manifest(self) -> dict[str, Any]:
        import anthropic

        return {"provider": self.provider, "model_id": self.model_id, "effort": self.effort,
                "fallbacks": "default" if self.use_fallbacks else None,
                "sdk": f"anthropic-python {anthropic.__version__}"}


class AnthropicAdapter:
    """Claude via the official Anthropic SDK with Pydantic structured outputs."""

    provider = "anthropic"

    def __init__(self, config: ModelConfig | None = None, client: Any | None = None):
        import anthropic

        self.config = config or ModelConfig.from_env()
        self.model_id = self.config.model_id
        self._anthropic = anthropic
        self.client = client or anthropic.Anthropic()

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

    def generate(self, system: str, messages: list[dict[str, Any]], schema: type[T],
                 budget: CallBudget) -> ModelResponse:
        a = self._anthropic
        t0 = time.monotonic()
        kwargs: dict[str, Any] = dict(
            model=self.model_id,
            max_tokens=budget.max_output_tokens,
            system=system,
            messages=messages,
            output_format=schema,
            output_config={"effort": self.config.effort},
            timeout=budget.timeout_s,
        )
        try:
            if self.config.use_fallbacks:
                resp = self.client.beta.messages.parse(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
                )
            else:
                resp = self.client.messages.parse(**kwargs)
        except a.BadRequestError as e:
            return self._error(t0, f"bad_request: {e.message}")
        except a.AuthenticationError:
            return self._error(t0, "authentication_error")
        except a.RateLimitError:
            return self._error(t0, "rate_limited")
        except a.APIStatusError as e:
            return self._error(t0, f"api_status_{e.status_code}")
        except a.APIConnectionError:
            return self._error(t0, "connection_error")
        except TypeError as e:  # SDK raises TypeError when no credentials can be resolved
            if "authentication" in str(e).lower():
                return self._error(t0, "authentication_error: no API credentials configured")
            raise
        latency = (time.monotonic() - t0) * 1000
        usage = getattr(resp, "usage", None)
        in_tok = int(getattr(usage, "input_tokens", 0) or 0)
        in_tok += int(getattr(usage, "cache_read_input_tokens", 0) or 0)
        in_tok += int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
        out_tok = int(getattr(usage, "output_tokens", 0) or 0)
        text = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text")
        served_by = getattr(resp, "model", None)
        if resp.stop_reason == "refusal":
            return ModelResponse(None, text, in_tok, out_tok, latency, self.model_id, self.provider,
                                 stop_reason="refusal", error="refusal", served_by=served_by)
        if resp.stop_reason == "max_tokens":
            return ModelResponse(None, text, in_tok, out_tok, latency, self.model_id, self.provider,
                                 stop_reason="max_tokens", error="max_tokens", served_by=served_by)
        parsed = getattr(resp, "parsed_output", None)
        err = None if parsed is not None else "unparsed_output"
        return ModelResponse(parsed, text, in_tok, out_tok, latency, self.model_id, self.provider,
                             stop_reason=resp.stop_reason, error=err, served_by=served_by)

    def _error(self, t0: float, msg: str) -> ModelResponse:
        return ModelResponse(None, "", 0, 0, (time.monotonic() - t0) * 1000, self.model_id,
                             self.provider, error=msg)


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
        self.calls.append({"system": system, "messages": messages, "schema": schema.__name__})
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
                             self.provider, stop_reason="end_turn")


def make_adapter(config: ModelConfig | None = None) -> ModelAdapter:
    config = config or ModelConfig.from_env()
    if config.provider == "anthropic":
        return AnthropicAdapter(config)
    raise ValueError(f"unsupported provider {config.provider!r}")
