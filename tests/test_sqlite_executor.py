import pytest

from agentic_data.execution.executor import run_sqlite_isolated
from agentic_data.execution.registry import file_sha256
from agentic_data.types import ErrorCategory, QueryBudget

B = QueryBudget(timeout_s=3, max_rows=50)


def test_simple_aggregate(toy_executor):
    ex, _ = toy_executor
    r = ex.execute("toy", "SELECT COUNT(*) AS n FROM orders WHERE order_date >= '2024-10-01'", B)
    assert r.ok, r.error_message
    assert r.columns == ["n"] and r.rows == [[4]]
    assert r.row_count == 1 and not r.truncated and r.result_checksum


def test_join_with_allowed_columns(toy_executor):
    ex, _ = toy_executor
    r = ex.execute(
        "toy",
        "SELECT c.region, SUM(o.net_total) FROM orders o JOIN customers c "
        "ON o.customer_id = c.customer_id WHERE o.order_date LIKE '2024-1%' GROUP BY c.region "
        "ORDER BY c.region",
        B,
    )
    assert r.ok, r.error_message
    assert r.rows == [["East", 5.5], ["West", 30.0]]


def test_row_cap_marks_truncated(toy_executor):
    ex, _ = toy_executor
    r = ex.execute("toy", "SELECT order_id FROM orders", B)
    assert r.ok and r.truncated and len(r.rows) == 50 and r.row_count is None
    assert r.result_checksum is None


def test_row_cap_is_failure_under_fetch_all(toy_executor):
    ex, _ = toy_executor
    r = ex.execute("toy", "SELECT order_id FROM orders", QueryBudget(max_rows=50, fetch_all=True))
    assert r.error_category == ErrorCategory.RESULT_LIMIT


def test_no_limit_appended(toy_executor):
    ex, _ = toy_executor
    r = ex.execute("toy", "SELECT order_id FROM orders", QueryBudget(max_rows=5000, fetch_all=True))
    assert r.ok and r.row_count == 2004


def test_empty_result_is_success(toy_executor):
    ex, _ = toy_executor
    r = ex.execute("toy", "SELECT * FROM orders WHERE order_date > '2030-01-01'", B)
    assert r.ok and r.rows == [] and r.row_count == 0


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM orders",
        "UPDATE orders SET net_total = 0",
        "DROP TABLE orders",
        "SELECT * FROM secrets",
        "SELECT email FROM customers",
        "SELECT 1; DELETE FROM orders",
        "ATTACH DATABASE ':memory:' AS m",
        "PRAGMA writable_schema = 1",
        "SELECT load_extension('x')",
        "SELECT name FROM sqlite_master",
    ],
)
def test_policy_blocks_and_db_unchanged(toy_executor, toy_db, sql):
    ex, _ = toy_executor
    before = file_sha256(toy_db)
    r = ex.execute("toy", sql, B)
    assert not r.ok
    assert r.error_category in (ErrorCategory.POLICY, ErrorCategory.PARSE)
    assert file_sha256(toy_db) == before
    assert "s3cr3t" not in str(r.model_dump())


# Engine-layer tests bypass the AST gate entirely to prove defense in depth.
@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM orders",
        "INSERT INTO orders VALUES (9999, 1, '2024-01-01', 1)",
        "CREATE TABLE x (a)",
        "SELECT * FROM secrets",
        "SELECT email FROM customers",
        "ATTACH DATABASE ':memory:' AS m",
        "SELECT name FROM sqlite_master",
        "SELECT load_extension('x')",
        "PRAGMA writable_schema = 1",
        "SELECT randomblob(10)",
    ],
)
def test_engine_layer_denies_without_ast_gate(toy_executor, toy_db, sql):
    _, entry = toy_executor
    before = file_sha256(toy_db)
    raw = run_sqlite_isolated(entry, sql, B)
    assert raw["error_category"] != "none", raw
    assert file_sha256(toy_db) == before
    assert "s3cr3t" not in str(raw)


def test_timeout_on_heavy_query(toy_executor):
    _, entry = toy_executor
    sql = ("WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n) "
           "SELECT COUNT(*) FROM n")
    raw = run_sqlite_isolated(entry, sql, QueryBudget(timeout_s=1, max_rows=10))
    assert raw["error_category"] == "timeout", raw


def test_heavy_cross_join_times_out_through_gate(toy_executor):
    ex, _ = toy_executor
    sql = "SELECT COUNT(*) FROM orders a, orders b, orders c"
    r = ex.execute("toy", sql, QueryBudget(timeout_s=1))
    assert r.error_category == ErrorCategory.TIMEOUT


def test_unknown_column_is_recoverable(toy_executor):
    ex, _ = toy_executor
    r = ex.execute("toy", "SELECT revenue FROM orders", B)
    assert r.error_category == ErrorCategory.UNKNOWN_COLUMN
    assert r.error_category.recoverable
