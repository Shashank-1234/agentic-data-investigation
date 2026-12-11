"""API contract tests with a scripted fake model (mechanics, not model quality)."""

import time
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from agentic_data.agent.model import FakeModelAdapter
from agentic_data.api.app import Settings, create_app
from fixtures.commerce import generate as gen
from tests.test_investigation import responder

ROOT = Path(__file__).resolve().parents[1]


def model_responder(system, messages, schema):
    prompt = messages[-1]["content"]
    if schema.__name__ == "SqlGeneration" and "<question>\nWhat was revenue" in prompt:
        return {"sql": "", "intent_summary": "", "needs_clarification": True,
                "clarifying_question": "Gross or net revenue?"}
    if schema.__name__ == "SqlGeneration" and "net revenue by region" in prompt.lower():
        return {"sql": "SELECT r.region_name, ROUND(SUM(o.net_total),2) AS net FROM orders o JOIN customers c "
                       "ON c.customer_id=o.customer_id JOIN regions r ON r.region_id=c.region_id "
                       "WHERE o.status='completed' AND o.order_date LIKE '2025-11%' GROUP BY 1 ORDER BY 1",
                "intent_summary": "November net revenue by region", "assumptions": ["completed orders only"]}
    if schema.__name__ == "SqlGeneration" and "how many orders" in prompt.lower():
        return {"sql": "SELECT COUNT(*) AS n FROM orders", "intent_summary": "count orders"}
    return responder(system, messages, schema)


@pytest.fixture()
def client(tmp_path):
    fx = tmp_path / "fx"
    for sc in gen.SCENARIOS:
        gen.write_sqlite(gen.generate(sc), fx / f"commerce_{sc}.sqlite")
    reg = {"databases": [{"db_id": f"commerce_{sc}", "dialect": "sqlite", "purpose": "demo",
                          "path": str(fx / f"commerce_{sc}.sqlite"),
                          "glossary": str(ROOT / "fixtures/commerce/glossary.yaml"),
                          "descriptions": str(ROOT / "fixtures/commerce/descriptions.yaml")} for sc in gen.SCENARIOS]}
    rp = tmp_path / "registry.yaml"
    rp.write_text(yaml.safe_dump(reg))
    settings = Settings(registry_path=rp, data_dir=tmp_path / "app", runs_per_hour=6, embedder="hashing")
    app = create_app(settings, model=FakeModelAdapter(model_responder), embedder=None)
    return TestClient(app)


def wait(c, run_id, timeout=20):
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = c.get(f"/runs/{run_id}").json()
        if r["status"] not in ("queued", "running"):
            return r
        time.sleep(0.1)
    raise AssertionError("timeout")


def test_requires_session(client):
    assert client.post("/runs", json={"db_id": "commerce_volume_west", "question": "how many orders"}).status_code == 401


def test_catalogs_and_single_query(client):
    client.post("/session")
    cats = client.get("/catalogs").json()
    assert {c["db_id"] for c in cats} == {"commerce_volume_west", "commerce_discount_electronics"}
    rid = client.post("/runs", json={"db_id": "commerce_volume_west", "question": "Net revenue by region in November",
                                     "mode": "query"}).json()["run_id"]
    run = wait(client, rid)
    assert run["status"] == "succeeded"
    rep = run["report"]
    assert rep["chart"]["mark"] == "bar" and len(rep["evidence"]) == 1
    qid = rep["evidence"][0]["evidence_id"]
    q = client.get(f"/runs/{rid}/queries/{qid}").json()
    assert q["sql"].startswith("SELECT") and q["snapshot_id"]
    csv = client.get(f"/runs/{rid}/queries/{qid}?format=csv")
    assert csv.headers["content-type"].startswith("text/csv") and "region_name" in csv.text


def test_single_value_claim_is_verified(client):
    client.post("/session")
    rid = client.post("/runs", json={"db_id": "commerce_volume_west", "question": "How many orders are there?"}).json()["run_id"]
    rep = wait(client, rid)["report"]
    assert rep["claims"][0]["verified"] and rep["claims"][0]["value"] == "9898"


def test_investigation_run_and_sse(client):
    client.post("/session")
    q = "Why did net revenue fall in November 2025 compared with October? Which regions contributed most?"
    rid = client.post("/runs", json={"db_id": "commerce_volume_west", "question": q, "mode": "investigate"}).json()["run_id"]
    run = wait(client, rid)
    assert run["status"] == "complete"
    assert all(c["verified"] for c in run["report"]["claims"])
    with client.stream("GET", f"/runs/{rid}/events") as s:
        body = "".join(s.iter_text())
    assert "event: decision" in body and "event: run_finished" in body


def test_clarification_follow_up(client):
    client.post("/session")
    rid = client.post("/runs", json={"db_id": "commerce_volume_west", "question": "What was revenue in November?"}).json()["run_id"]
    run = wait(client, rid)
    assert run["status"] == "needs_clarification" and run["report"]["clarifying_question"]
    child = client.post(f"/runs/{rid}/clarify", json={"answer": "net revenue"}).json()
    run2 = client.get(f"/runs/{child['run_id']}").json()
    assert run2["parent_run_id"] == rid and "Clarification from the user: net revenue" in run2["question"]


def test_session_isolation(client, tmp_path):
    client.post("/session")
    rid = client.post("/runs", json={"db_id": "commerce_volume_west", "question": "How many orders are there?"}).json()["run_id"]
    wait(client, rid)
    other = TestClient(client.app)
    other.post("/session")
    assert other.get(f"/runs/{rid}").status_code == 404


def test_input_bounds_and_unknown_db(client):
    client.post("/session")
    assert client.post("/runs", json={"db_id": "../etc/passwd", "question": "x" * 10}).status_code == 400
    assert client.post("/runs", json={"db_id": "commerce_volume_west", "question": "x" * 1001}).status_code == 422
    assert client.post("/runs", json={"db_id": "commerce_volume_west", "question": "q", "mode": "shell"}).status_code == 422


def test_rate_limit(client):
    client.post("/session")
    codes = [client.post("/runs", json={"db_id": "commerce_volume_west", "question": "How many orders are there?"}).status_code
             for _ in range(8)]
    assert codes[:6] == [200] * 6 and codes[6] == 429


def test_no_eval_endpoints(client):
    assert client.get("/eval").status_code == 404
    assert client.get("/gold").status_code == 404
    assert client.get("/docs").status_code == 404


def test_refusal_through_api(client):
    client.post("/session")
    rid = client.post("/runs", json={"db_id": "commerce_volume_west", "question": "Delete all refunds please",
                                     "mode": "investigate"}).json()["run_id"]
    assert wait(client, rid)["status"] == "refused"
