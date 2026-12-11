"""Spend guard, usage ledger and paid-response cache (no network: a fake SDK client)."""

import threading
from types import SimpleNamespace

import anthropic
import httpx
import pytest

from agentic_data.agent.model import AnthropicAdapter, CallBudget, ModelConfig
from agentic_data.agent.schemas import SqlGeneration
from agentic_data.agent.spend import BudgetExceeded, Pricing, ResponseCache, SpendLedger

HAIKU = "claude-haiku-5-5"


class FakeUsage:
    def __init__(self, inp, out, think=0, cr=0, cw=0):
        self.d = {"input_tokens": inp, "output_tokens": out, "cache_read_input_tokens": cr,
                  "cache_creation_input_tokens": cw, "cache_creation": None,
                  "output_tokens_details": {"thinking_tokens": think}}

    def model_dump(self, mode="json"):
        return dict(self.d)


class FakeClient:
    """Mimics the SDK surface the adapter uses. `script` is a list of responses or exceptions."""

    def __init__(self, script, count=1000):
        self.script = list(script)
        self.count = count
        self.parse_calls = 0
        self.count_calls = 0
        self.messages = SimpleNamespace(parse=self._parse, count_tokens=self._count)
        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=self._beta_parse))
        self.models = SimpleNamespace(list=lambda **k: [])

    def _count(self, **kw):
        self.count_calls += 1
        return SimpleNamespace(input_tokens=self.count)

    def _beta_parse(self, **kw):
        raise AssertionError("fallbacks must not be sent for Haiku 5.5")

    def _parse(self, **kw):
        assert "fallbacks" not in kw
        self.parse_calls += 1
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def ok_response(sql="SELECT 1", inp=1000, out=300, think=200, stop="end_turn"):
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text='{"sql": "%s"}' % sql)],
        usage=FakeUsage(inp, out, think), model=HAIKU, stop_reason=stop, _request_id="req_test",
        parsed_output=SqlGeneration(sql=sql, intent_summary="t") if stop == "end_turn" else None)


def status_error(code):
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    resp = httpx.Response(code, request=req)
    cls = {429: anthropic.RateLimitError, 529: anthropic.InternalServerError,
           400: anthropic.BadRequestError}.get(code, anthropic.APIStatusError)
    return cls("err", response=resp, body=None)


@pytest.fixture()
def ledger(tmp_path):
    led = SpendLedger(tmp_path / "ledger.sqlite")
    led.set_cap(1.00)
    return led


def adapter(ledger, tmp_path, script, count=1000, ns=""):
    return AnthropicAdapter(ModelConfig(model_id=HAIKU, cache_namespace=ns), client=FakeClient(script, count),
                            ledger=ledger, cache=ResponseCache(tmp_path / "responses.sqlite"))


MSG = [{"role": "user", "content": "q"}]


def test_pricing_matches_docs_and_is_conservative():
    p = Pricing()
    # 1000 in + 300 out at $0.10 / $0.50 per MTok
    assert p.actual(HAIKU, {"input_tokens": 1000, "output_tokens": 300}) == pytest.approx(0.00025)
    assert p.actual(HAIKU, {"input_tokens": 0, "cache_read_input_tokens": 50_000, "output_tokens": 0}) == pytest.approx(0.0005)
    # long-context tier above 100k prompt tokens
    assert p.actual(HAIKU, {"input_tokens": 200_000, "output_tokens": 0}) == pytest.approx(0.10)
    worst = p.worst_case(HAIKU, 1000, 4096)
    assert worst >= p.actual(HAIKU, {"input_tokens": 1000, "output_tokens": 4096})
    with pytest.raises(BudgetExceeded):
        p.worst_case("claude-opus-5-5", 10, 10)  # incomplete pricing -> refused


def test_records_actual_usage_and_cost(ledger, tmp_path):
    ad = adapter(ledger, tmp_path, [ok_response()])
    ad.run_tag = "t1"
    r = ad.generate("sys", MSG, SqlGeneration, CallBudget(4096))
    assert r.ok and r.thinking_tokens == 200 and r.served_by == HAIKU and not r.cached
    assert r.cost_usd == pytest.approx(0.00025)
    rep = ledger.report("t1")
    assert rep["requests"] == 1 and rep["spent_usd_scope"] == pytest.approx(0.00025)
    assert rep["thinking_tokens"] == 200 and rep["reserved_usd_open"] == 0


def test_cache_replay_is_free_and_bypassable(ledger, tmp_path):
    ad = adapter(ledger, tmp_path, [ok_response(), ok_response("SELECT 2")])
    first = ad.generate("sys", MSG, SqlGeneration, CallBudget(4096))
    again = ad.generate("sys", MSG, SqlGeneration, CallBudget(4096))
    assert again.cached and again.parsed.sql == first.parsed.sql and again.cost_usd == first.cost_usd
    assert ad.client.parse_calls == 1 and ledger.spent() == pytest.approx(first.cost_usd)
    fresh = adapter(ledger, tmp_path, [ok_response("SELECT 2")], ns="repeat-1")
    assert fresh.generate("sys", MSG, SqlGeneration, CallBudget(4096)).parsed.sql == "SELECT 2"


def test_resample_is_a_new_paid_sample_not_a_replay(ledger, tmp_path):
    ad = adapter(ledger, tmp_path, [ok_response(), ok_response("SELECT 2")])
    first = ad.generate("sys", MSG, SqlGeneration, CallBudget(4096))
    resample = ad.generate("sys", MSG, SqlGeneration, CallBudget(4096, sample=1))
    assert not resample.cached and resample.parsed.sql == "SELECT 2" and ad.client.parse_calls == 2
    assert ledger.spent() == pytest.approx(first.cost_usd + resample.cost_usd)
    again = ad.generate("sys", MSG, SqlGeneration, CallBudget(4096, sample=1))  # resume replays sample 1
    assert again.cached and again.parsed.sql == "SELECT 2" and ad.client.parse_calls == 2


def test_refuses_without_cap(tmp_path):
    led = SpendLedger(tmp_path / "nocap.sqlite")
    ad = adapter(led, tmp_path, [ok_response()])
    r = ad.generate("sys", MSG, SqlGeneration, CallBudget(4096))
    assert not r.ok and r.error.startswith("spend_cap") and ad.client.parse_calls == 0


def test_pre_call_check_stops_before_exceeding_cap(ledger, tmp_path):
    ledger.set_cap(0.003)
    # worst case per call ~ (1000*1.1+64)*0.125/1e6 + 4096*0.5/1e6 = ~0.00219; actual 0.00025
    ad = adapter(ledger, tmp_path, [ok_response(sql=f"SELECT {i}") for i in range(10)])
    results = [ad.generate("sys", [{"role": "user", "content": f"q{i}"}], SqlGeneration, CallBudget(4096))
               for i in range(10)]
    made = ad.client.parse_calls
    assert any(r.error and r.error.startswith("spend_cap") for r in results)
    assert ledger.spent() <= 0.003
    # it stops while worst-case still fits; never sends a request that could cross the cap
    n_in = ad.count_tokens("sys", MSG, SqlGeneration)  # includes structured-output schema padding
    assert ledger.spent() + Pricing().worst_case(HAIKU, n_in, 4096) > 0.003 - 1e-12
    assert made < 10


def test_retries_each_pass_the_guard_and_errors_are_unbilled(ledger, tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    ad = adapter(ledger, tmp_path, [status_error(529), status_error(429), ok_response()])
    r = ad.generate("sys", MSG, SqlGeneration, CallBudget(4096))
    assert r.ok and r.attempts == 3 and ad.client.count_calls == 3
    rows = ledger._conn().execute("SELECT cost_basis, cost_usd FROM requests ORDER BY ts").fetchall()
    assert [b for b, _ in rows] == ["api_error_unbilled", "api_error_unbilled", "actual_usage"]
    assert ledger.reserved() == 0


def test_timeout_is_charged_at_worst_case(ledger, tmp_path):
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    ad = adapter(ledger, tmp_path, [anthropic.APITimeoutError(req), ok_response()])
    r = ad.generate("sys", MSG, SqlGeneration, CallBudget(4096))
    assert r.ok and r.attempts == 2
    basis = [b for (b,) in ledger._conn().execute("SELECT cost_basis FROM requests ORDER BY ts")]
    assert basis[0] == "worst_case_unknown"
    assert ledger.spent() > Pricing().worst_case(HAIKU, 1000, 4096)  # worst case + actual


def test_bad_request_not_retried(ledger, tmp_path):
    ad = adapter(ledger, tmp_path, [status_error(400), ok_response()])
    r = ad.generate("sys", MSG, SqlGeneration, CallBudget(4096))
    assert r.error.startswith("bad_request") and ad.client.parse_calls == 1


def test_max_tokens_stop_is_billed_and_cached(ledger, tmp_path):
    ad = adapter(ledger, tmp_path, [ok_response(stop="max_tokens", out=4096)])
    r = ad.generate("sys", MSG, SqlGeneration, CallBudget(4096))
    assert r.error == "max_tokens" and r.cost_usd > 0
    again = ad.generate("sys", MSG, SqlGeneration, CallBudget(4096))
    assert again.cached and again.error == "max_tokens" and ad.client.parse_calls == 1


def test_concurrent_reservations_never_exceed_cap(tmp_path):
    led = SpendLedger(tmp_path / "conc.sqlite")
    led.set_cap(0.05)
    granted = []

    def worker():
        for _ in range(20):
            try:
                rid = led.reserve(HAIKU, 0.004)
            except BudgetExceeded:
                return
            granted.append(rid)
            led.settle(rid, model_requested=HAIKU, cost_usd=0.004, cost_basis="test")

    threads = [threading.Thread(target=worker) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert led.spent() <= 0.05 + 1e-12 and len(granted) == 12


def test_stale_reservation_charged_at_worst_case(ledger):
    ledger.reserve(HAIKU, 0.01)
    assert ledger.remaining() == pytest.approx(0.99)
    assert ledger.settle_stale(older_than_s=-1) == 1
    assert ledger.spent() == pytest.approx(0.01) and ledger.reserved() == 0


def test_account_errors_from_token_count_stop_before_any_paid_call(ledger, tmp_path):
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages/count_tokens")
    err = anthropic.BadRequestError("Your credit balance is too low to access the Anthropic API.",
                                    response=httpx.Response(400, request=req), body=None)
    ad = adapter(ledger, tmp_path, [ok_response()])

    def bad_count(**kw):
        raise err

    ad.client.messages.count_tokens = bad_count
    r = ad.generate("sys", MSG, SqlGeneration, CallBudget(4096))
    assert r.error.startswith("no_credits") and ad.client.parse_calls == 0
    assert ledger.reserved() == 0 and ledger.spent() == 0


def test_measurement_count_never_estimates_but_guard_count_does(ledger, tmp_path, monkeypatch):
    monkeypatch.setattr("agentic_data.agent.model.time.sleep", lambda s: None)
    ad = adapter(ledger, tmp_path, [ok_response()])

    def flaky(**kw):
        raise ConnectionError("throttled")
    ad.client.messages.count_tokens = flaky
    assert ad.count_tokens_exact("", MSG, retries=2) is None  # measurement: unknown, not a guess
    assert ad.count_tokens("", MSG) > 0  # guard: pessimistic estimate keeps the pre-call check safe
    calls = iter([ConnectionError("throttled"), SimpleNamespace(input_tokens=321)])

    def recovers(**kw):
        v = next(calls)
        if isinstance(v, Exception):
            raise v
        return v
    ad.client.messages.count_tokens = recovers
    assert ad.count_tokens_exact("", MSG, retries=2) == 321
