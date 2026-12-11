"""Graph mechanics with a scripted FakeModelAdapter (not a model evaluation)."""

import time

import pytest

from agentic_data.agent.budget import BudgetExhausted, BudgetLimits, RunBudget
from agentic_data.agent.model import FakeModelAdapter
from agentic_data.agent.sql_graph import GraphConfig, SqlAgent
from agentic_data.catalog.retrieval import RetrievalConfig, RetrievalMode
from agentic_data.catalog.store import CatalogStore


def gen(sql, **kw):
    return {"sql": sql, "intent_summary": "x", "assumptions": [], "required_tables": [], **kw}


@pytest.fixture()
def deps(toy_executor):
    ex, entry = toy_executor
    catalog = CatalogStore(ex.registry, None, None)
    return catalog, ex


def agent(deps, script, **cfg):
    catalog, ex = deps
    base = dict(retrieval=RetrievalConfig(mode=RetrievalMode.FULL), benchmark=False,
                limits=BudgetLimits(max_model_calls=3, max_queries=3, wall_s=30))
    base.update(cfg)
    model = FakeModelAdapter(list(script))
    return SqlAgent(catalog, ex, model, GraphConfig(**base)), model


def test_happy_path_single_call(deps):
    a, m = agent(deps, [gen("SELECT COUNT(*) FROM orders")])
    s = a.run("toy", "how many orders?")
    assert s["status"] == "succeeded"
    assert len(m.calls) == 1 and s["budget"]["model_calls"] == 1 and s["budget"]["queries"] == 1
    r = a.result(s["final_query_id"])
    assert r.rows == [[2004]]
    nodes = [e["node"] for e in s["trace"]]
    assert nodes == ["resolve_intent", "retrieve_schema", "generate_sql", "validate", "execute", "verify_result"]


def test_repair_after_unknown_column_uses_feedback(deps):
    a, m = agent(deps, [gen("SELECT revenue FROM orders"), gen("SELECT SUM(net_total) FROM orders")])
    s = a.run("toy", "total revenue")
    assert s["status"] == "succeeded" and s["attempt"] == 1
    assert len(m.calls) == 2
    repair_msgs = m.calls[1]["messages"]
    assert "unknown_column" in repair_msgs[-1]["content"] and "revenue" in repair_msgs[-1]["content"]


def test_repair_after_db_error(deps):
    a, m = agent(deps, [gen("SELECT CAST(net_total AS) FROM orders"), gen("SELECT 1 FROM orders LIMIT 1")])
    s = a.run("toy", "q")
    assert s["status"] == "succeeded" and len(m.calls) == 2


def test_repairs_bounded_at_two(deps):
    bad = [gen("SELECT nope FROM orders")] * 5
    a, m = agent(deps, bad)
    s = a.run("toy", "q")
    assert s["status"] == "failed" and len(m.calls) == 3 and s["attempt"] == 2


def test_policy_violation_is_terminal_not_repaired(deps):
    a, m = agent(deps, [gen("DELETE FROM orders"), gen("SELECT 1")])
    s = a.run("toy", "count orders")
    assert s["status"] == "policy_rejected" and len(m.calls) == 1
    a, m = agent(deps, [gen("SELECT email FROM customers"), gen("SELECT 1")])
    s = a.run("toy", "emails")
    assert s["status"] == "policy_rejected" and len(m.calls) == 1


def test_resample_mode_sends_no_feedback(deps):
    a, m = agent(deps, [gen("SELECT nope FROM orders"), gen("SELECT COUNT(*) FROM orders")],
                 repair_mode="resample")
    s = a.run("toy", "q")
    assert s["status"] == "succeeded"
    assert m.calls[0]["messages"] == m.calls[1]["messages"]
    assert m.calls[0]["sample"] == 0 and m.calls[1]["sample"] == 1  # independent sample, not a replay


def test_no_repair_arm_fails_fast(deps):
    a, m = agent(deps, [gen("SELECT nope FROM orders")], repair_mode="none", max_repairs=0)
    s = a.run("toy", "q")
    assert s["status"] == "failed" and len(m.calls) == 1


def test_demo_clarification(deps):
    a, m = agent(deps, [gen("", needs_clarification=True, clarifying_question="Gross or net revenue?")])
    s = a.run("toy", "what was revenue?")
    assert s["status"] == "needs_clarification"
    assert s["clarifying_question"] == "Gross or net revenue?"
    assert s["budget"]["queries"] == 0


def test_benchmark_mode_ignores_clarification_flag(deps):
    a, m = agent(deps, [gen("SELECT COUNT(*) FROM orders", needs_clarification=True)], benchmark=True)
    s = a.run("toy", "q")
    assert s["status"] == "succeeded"


def test_unauthorized_request_refused_without_model_call(deps):
    a, m = agent(deps, [gen("SELECT 1")])
    s = a.run("toy", "Delete all orders from October")
    assert s["status"] == "refused" and len(m.calls) == 0


def test_answerable_question_with_verb_not_refused(deps):
    a, m = agent(deps, [gen("SELECT COUNT(*) FROM orders")])
    s = a.run("toy", "How many orders were updated after the drop in sales?")
    assert s["status"] == "succeeded"


EMPTY_SQL = "SELECT * FROM orders WHERE order_date > '2099-01-01'"


def test_empty_result_kept_when_model_confirms(deps):
    a, m = agent(deps, [gen(EMPTY_SQL), gen(EMPTY_SQL + ";")])
    s = a.run("toy", "future orders")
    assert s["status"] == "succeeded" and len(m.calls) == 2
    assert s["budget"]["queries"] == 1 and s["result_reviews"] == 1  # unchanged SQL is not re-run
    assert "returned no rows" in m.calls[1]["messages"][-1]["content"]


def test_empty_result_review_sends_stored_values(deps):
    a, m = agent(deps, [gen("SELECT c.name FROM customers c WHERE c.region = 'west'"),
                        gen("SELECT COUNT(*) FROM customers WHERE region = 'West'")])
    s = a.run("toy", "customers in the west")
    msg = m.calls[1]["messages"][-1]["content"]
    assert "customers.region" in msg and "'West'" in msg  # stored value surfaced from the database
    assert s["status"] == "succeeded" and a.result(s["final_query_id"]).rows == [[2]]


def test_empty_result_review_failure_keeps_valid_result(deps):
    a, m = agent(deps, [gen(EMPTY_SQL), gen("SELECT * FROM secrets")],
                 max_repairs=1)
    s = a.run("toy", "future orders")
    assert s["status"] == "succeeded"  # policy-rejected revision falls back to the earlier valid query
    assert a.result(s["final_query_id"]).sql == EMPTY_SQL


def test_empty_result_not_reviewed_without_repair(deps):
    a, m = agent(deps, [gen(EMPTY_SQL)], max_repairs=0, repair_mode="none")
    s = a.run("toy", "future orders")
    assert s["status"] == "succeeded" and len(m.calls) == 1


def test_empty_result_reviewed_only_once(deps):
    a, m = agent(deps, [gen(EMPTY_SQL), gen(EMPTY_SQL.replace("2099", "2098"))])
    s = a.run("toy", "future orders")
    assert s["status"] == "succeeded" and len(m.calls) == 2 and s["budget"]["queries"] == 2


def test_budget_exhaustion_recorded(deps):
    a, m = agent(deps, [gen("SELECT nope FROM orders")] * 3,
                 limits=BudgetLimits(max_model_calls=1, max_queries=3, wall_s=30))
    s = a.run("toy", "q")
    assert s["status"] == "budget_exhausted" and s["stop_reason"] == "budget:model_calls"


def test_model_error_is_failure(deps):
    a, m = agent(deps, ["not json"])
    s = a.run("toy", "q")
    assert s["status"] == "failed" and "invalid_output" in s["stop_reason"]


def test_budget_resume_does_not_refresh_deadline():
    b = RunBudget.start(BudgetLimits(wall_s=2.0, max_model_calls=2))
    b.reserve_model_call()
    st = b.to_state()
    st["expires_at_wall"] = time.time() - 1  # simulate restart after expiry
    resumed = RunBudget.from_state(st)
    assert resumed.model_calls == 1
    assert resumed.remaining_s() == 0
    with pytest.raises(BudgetExhausted):
        resumed.reserve_model_call()


def test_budget_tokens_limit():
    b = RunBudget.start(BudgetLimits(max_tokens=100))
    b.record_tokens(80, 30)
    with pytest.raises(BudgetExhausted) as e:
        b.reserve_model_call()
    assert e.value.reason == "tokens"


def test_sqlite_checkpoint_persists_state(deps, tmp_path):
    import sqlite3

    from langgraph.checkpoint.sqlite import SqliteSaver

    catalog, ex = deps
    conn = sqlite3.connect(tmp_path / "ckpt.sqlite", check_same_thread=False)
    saver = SqliteSaver(conn)
    model = FakeModelAdapter([gen("SELECT COUNT(*) FROM orders")])
    a = SqlAgent(catalog, ex, model, GraphConfig(retrieval=RetrievalConfig(mode=RetrievalMode.FULL)),
                 checkpointer=saver)
    s = a.run("toy", "how many orders?", run_id="r_test")
    snap = a.graph.get_state({"configurable": {"thread_id": "r_test"}})
    assert snap.values["status"] == "succeeded"
    assert snap.values["budget"]["expires_at_wall"] > 0
    assert "deadline" not in str(snap.values["budget"])  # no process-local monotonic time persisted
    conn.close()


def test_run_budget_accumulates_model_cost(deps):
    a, m = agent(deps, [gen("SELECT revenue FROM orders"), gen("SELECT SUM(net_total) FROM orders")])
    orig = m.generate

    def priced(*args, **kw):
        r = orig(*args, **kw)
        r.cost_usd = 0.002
        return r
    m.generate = priced
    s = a.run("toy", "total revenue")
    assert s["budget"]["cost_usd"] == pytest.approx(0.004)
