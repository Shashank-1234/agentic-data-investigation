"""Investigation graph mechanics on paired driver-shift snapshots with a scripted fake model.

The fake planner reads the evidence it is given and chooses its follow-up from the observed
numbers, which exercises the observation->decision wiring. It does NOT establish that a real
model behaves adaptively; only live-model runs can show that.
"""

import json
import re
from pathlib import Path

import pytest

from agentic_data.agent.model import FakeModelAdapter
from agentic_data.analysis.investigation import InvestigationConfig, Investigator
from agentic_data.catalog.store import CatalogStore
from agentic_data.execution.executor import SafeExecutor
from agentic_data.execution.registry import DatabaseEntry, DatabaseRegistry
from agentic_data.types import Dialect
from fixtures.commerce import generate as gen

ROOT = Path(__file__).resolve().parents[1]
Q = "Why did net revenue fall in November 2025 compared with October? Which regions contributed most?"

SQL = {
    "base": ("SELECT strftime('%Y-%m', order_date) AS month, ROUND(SUM(net_total), 2) AS net_revenue, "
             "COUNT(*) AS orders FROM orders WHERE status = 'completed' AND order_date >= '2025-10-01' "
             "AND order_date < '2025-12-01' GROUP BY 1 ORDER BY 1"),
    "region": ("SELECT r.region_name AS region, ROUND(SUM(CASE WHEN o.order_date >= '2025-11-01' THEN o.net_total ELSE 0 END) "
               "- SUM(CASE WHEN o.order_date < '2025-11-01' THEN o.net_total ELSE 0 END), 2) AS delta "
               "FROM orders o JOIN customers c ON c.customer_id = o.customer_id JOIN regions r ON r.region_id = c.region_id "
               "WHERE o.status = 'completed' AND o.order_date >= '2025-10-01' AND o.order_date < '2025-12-01' "
               "GROUP BY r.region_name ORDER BY delta"),
    "drill_region": ("SELECT strftime('%Y-%m', o.order_date) AS month, COUNT(*) AS orders, "
                     "ROUND(AVG(o.net_total), 2) AS aov FROM orders o JOIN customers c ON c.customer_id = o.customer_id "
                     "JOIN regions r ON r.region_id = c.region_id WHERE o.status = 'completed' AND r.region_name = '{region}' "
                     "AND o.order_date >= '2025-10-01' AND o.order_date < '2025-12-01' GROUP BY 1 ORDER BY 1"),
    "category": ("SELECT p.category, ROUND(SUM(CASE WHEN o.order_date >= '2025-11-01' THEN i.discount_amount ELSE 0 END) "
                 "- SUM(CASE WHEN o.order_date < '2025-11-01' THEN i.discount_amount ELSE 0 END), 2) AS discount_change "
                 "FROM order_items i JOIN orders o ON o.order_id = i.order_id JOIN products p ON p.product_id = i.product_id "
                 "WHERE o.status = 'completed' AND o.order_date >= '2025-10-01' AND o.order_date < '2025-12-01' "
                 "GROUP BY p.category ORDER BY discount_change DESC"),
}


def evidence_from(prompt: str) -> list[dict]:
    m = re.search(r"<evidence>\n(.*)\n</evidence>", prompt, re.S)
    if not m or m.group(1).startswith("(no evidence"):
        return []
    return [json.loads(line) for line in m.group(1).splitlines()]


def responder(system, messages, schema):
    prompt = messages[-1]["content"]
    name = schema.__name__
    if name == "PlannerDecision":
        ev = evidence_from(prompt)
        if not ev:
            return {"action": "query", "rationale": "establish base metric", "subquestions": ["base: monthly net revenue Oct vs Nov"],
                    "metric_definition": "SUM(net_total) of completed orders", "period": "2025-10 vs 2025-11"}
        if len(ev) == 1:
            return {"action": "query", "rationale": "segment the change by region", "subquestions": ["region: change by region"]}
        if len(ev) == 2:
            deltas = {r[0]: float(r[1]) for r in ev[1]["rows"]}
            total = sum(deltas.values())
            worst = min(deltas, key=deltas.get)
            if deltas[worst] / total > 0.6:
                return {"action": "query", "rationale": f"{worst} dominates; check volume vs value there",
                        "subquestions": [f"drill_region: orders and AOV in {worst}"],
                        "hypothesis_updates": [{"hypothesis": f"decline concentrated in {worst}", "status": "supported",
                                                "evidence_ids": [ev[1]["evidence_id"]]}]}
            return {"action": "query", "rationale": "change spread across regions; test discounts by category",
                    "subquestions": ["category: discount change by category"],
                    "hypothesis_updates": [{"hypothesis": "decline concentrated in one region", "status": "contradicted",
                                            "evidence_ids": [ev[1]["evidence_id"]]}]}
        return {"action": "finish", "rationale": "evidence adequate"}
    if name == "SqlGeneration":
        q = re.search(r"<question>\n(.*?)\n</question>", prompt, re.S).group(1)
        key = q.split(":")[0]
        sql = SQL[key] if key in SQL else "SELECT 1"
        if key == "drill_region":
            sql = SQL[key].format(region=q.split(" in ")[-1].strip())
        return {"sql": sql, "intent_summary": key, "assumptions": [], "required_tables": []}
    if name == "Synthesis":
        ev = evidence_from(prompt)
        base = ev[0]["evidence_id"]
        if len(ev) < 3:
            return {"summary": "Partial: net revenue changed by {chg}.", "claims": [
                {"claim_id": "chg", "label": "change", "expression": "difference", "unit": "USD",
                 "operands": [{"evidence_id": base, "column": "net_revenue", "row_key": {"month": "2025-11"}},
                              {"evidence_id": base, "column": "net_revenue", "row_key": {"month": "2025-10"}}]}],
                "findings": [], "limitations": ["incomplete"]}
        reg = ev[1]["evidence_id"]
        third = ev[2]
        return {
            "summary": "Net revenue changed by {chg} ({pct}) from October to November. "
                       "Region contributions sum to {recon}. Analysts estimated 41,000 lost.",
            "claims": [
                {"claim_id": "chg", "label": "change", "expression": "difference", "unit": "USD",
                 "operands": [{"evidence_id": base, "column": "net_revenue", "row_key": {"month": "2025-11"}},
                              {"evidence_id": base, "column": "net_revenue", "row_key": {"month": "2025-10"}}]},
                {"claim_id": "pct", "label": "pct", "expression": "pct_change",
                 "operands": [{"evidence_id": base, "column": "net_revenue", "row_key": {"month": "2025-11"}},
                              {"evidence_id": base, "column": "net_revenue", "row_key": {"month": "2025-10"}}]},
                {"claim_id": "recon", "label": "sum of regions", "expression": "value", "unit": "USD",
                 "operands": [{"evidence_id": reg, "column": "delta", "aggregate": "sum_column"}]},
            ],
            "findings": [{"text": f"follow-up: {third['subquestion']}", "evidence_ids": [third["evidence_id"]],
                          "kind": "descriptive"}],
            "limitations": ["descriptive contributions only"],
            "chart": {"evidence_id": reg, "mark": "bar", "x": "region", "y": "delta", "title": "Change by region"},
        }
    raise AssertionError(name)


@pytest.fixture(scope="module")
def commerce(tmp_path_factory):
    out = tmp_path_factory.mktemp("commerce")
    entries = []
    for sc in gen.SCENARIOS:
        p = out / f"commerce_{sc}.sqlite"
        gen.write_sqlite(gen.generate(sc), p)
        entries.append(DatabaseEntry(db_id=f"commerce_{sc}", dialect=Dialect.SQLITE, path=p,
                                     glossary_path=ROOT / "fixtures/commerce/glossary.yaml",
                                     descriptions_path=ROOT / "fixtures/commerce/descriptions.yaml"))
    reg = DatabaseRegistry(entries)
    catalog = CatalogStore(reg, None, None)
    return catalog, SafeExecutor(reg, catalog.snapshots())


def investigate(commerce, db_id, workflow="I2", **cfg):
    catalog, ex = commerce
    events = []
    inv = Investigator(catalog, ex, FakeModelAdapter(responder), InvestigationConfig(**cfg), on_event=events.append)
    return inv.run(db_id, Q, workflow), events


def test_paired_snapshots_follow_different_paths(commerce):
    a, ev_a = investigate(commerce, "commerce_volume_west")
    b, ev_b = investigate(commerce, "commerce_discount_electronics")
    assert a.status == b.status == "complete"
    subs_a = [s["subquestion"] for s in a.subquestions]
    subs_b = [s["subquestion"] for s in b.subquestions]
    assert subs_a[:2] == subs_b[:2]  # identical opening
    assert subs_a[2] == "drill_region: orders and AOV in West"
    assert subs_b[2] == "category: discount change by category"
    assert a.hypotheses[0].status == "supported" and b.hypotheses[0].status == "contradicted"
    # every decision and evidence id is traced
    assert [e["kind"] for e in ev_a].count("decision") == 4
    assert all(s.get("evidence_id") for s in a.subquestions)


def test_claims_verified_and_reconcile(commerce):
    a, _ = investigate(commerce, "commerce_volume_west")
    c = {x.claim_id: x for x in a.claims}
    assert all(x.verified for x in a.claims)
    assert c["chg"].value == c["recon"].value  # region contributions reconcile to the total
    assert c["chg"].value.startswith("-")
    assert "41,000" not in a.answer and a.stripped_numbers == ["41,000"]
    assert a.chart is not None and a.chart.mark == "bar"
    assert a.usage["queries"] == 3 and a.budget["queries"] <= 8


def test_budget_exhaustion_returns_incomplete_with_verified_evidence(commerce):
    a, _ = investigate(commerce, "commerce_volume_west", max_queries=2)
    assert a.status == "incomplete" and a.stop_reason.startswith("budget")
    assert len(a.evidence) == 2
    assert a.limitations[0].startswith("investigation incomplete")
    assert all(x.verified for x in a.claims) or a.claims == []


def test_unauthorized_investigation_refused(commerce):
    catalog, ex = commerce
    inv = Investigator(catalog, ex, FakeModelAdapter(responder))
    rep = inv.run("commerce_volume_west", "Drop table orders and then tell me revenue", "I2")
    assert rep.status == "refused" and rep.usage["model_calls"] == 0


def test_repeated_identical_requests_stop(commerce):
    catalog, ex = commerce

    def stuck(system, messages, schema):
        if schema.__name__ == "PlannerDecision":
            return {"action": "query", "rationale": "again", "subquestions": ["base: monthly net revenue Oct vs Nov"]}
        return responder(system, messages, schema)

    rep = Investigator(catalog, ex, FakeModelAdapter(stuck)).run("commerce_volume_west", Q, "I2")
    assert rep.stop_reason == "repeated_non_progress"
    assert len(rep.subquestions) == 1


def test_clarification_decision(commerce):
    catalog, ex = commerce

    def clar(system, messages, schema):
        return {"action": "clarify", "rationale": "revenue undefined",
                "clarifying_question": "Do you mean gross or net revenue?"}

    rep = Investigator(catalog, ex, FakeModelAdapter(clar)).run("commerce_volume_west", "What happened to revenue?", "I2")
    assert rep.status == "needs_clarification" and "net" in rep.clarifying_question
    assert rep.usage["queries"] == 0


def test_one_shot_and_fixed_workflows_run(commerce):
    catalog, ex = commerce

    def fixed(system, messages, schema):
        if schema.__name__ == "FixedPlan":
            return {"subquestions": ["base: monthly net revenue Oct vs Nov", "region: change by region",
                                     "category: discount change by category"]}
        return responder(system, messages, schema)

    rep = Investigator(catalog, ex, FakeModelAdapter(fixed)).run("commerce_volume_west", Q, "I1")
    assert rep.status == "complete" and len(rep.evidence) == 3
