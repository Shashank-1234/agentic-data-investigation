"""Direct negative tests of the PostgreSQL read-only role (not just agent prompts).

Requires a running PostgreSQL loaded by fixtures/commerce/pg_setup.py and:
  PG_ADMIN_DSN  (admin, used only to compute row invariants)
  DEMO_PG_DSN   (analyst_ro)
Skipped when those are not set.
"""

import os

import pytest

pytestmark = pytest.mark.postgres

RO = os.environ.get("DEMO_PG_DSN")
ADMIN = os.environ.get("PG_ADMIN_DSN")
if not (RO and ADMIN):
    pytest.skip("PostgreSQL DSNs not configured", allow_module_level=True)

import psycopg  # noqa: E402

from agentic_data.execution.postgres_executor import run_postgres  # noqa: E402
from agentic_data.execution.registry import DatabaseEntry  # noqa: E402
from agentic_data.types import Dialect, QueryBudget  # noqa: E402

SCHEMA = "commerce_volume_west"


def counts():
    with psycopg.connect(ADMIN) as c:
        return tuple(c.execute(f"SELECT COUNT(*) FROM {SCHEMA}.{t}").fetchone()[0]
                     for t in ("orders", "order_items", "refunds", "customers"))


@pytest.fixture(scope="module")
def before():
    return counts()


def ro_exec(stmt):
    """Execute directly as analyst_ro in autocommit (no READ ONLY wrapper): grants must hold alone."""
    with psycopg.connect(RO, autocommit=True) as c:
        c.execute(f"SET search_path = {SCHEMA}")
        return c.execute(stmt).fetchall() if stmt.lstrip().upper().startswith("SELECT") else c.execute(stmt)


@pytest.mark.parametrize("stmt", [
    "INSERT INTO orders VALUES (999999, 1, '2025-01-01', 'completed', 1, 0, 1)",
    "UPDATE orders SET net_total = 0",
    "DELETE FROM refunds",
    "TRUNCATE orders",
    "DROP TABLE orders",
    "CREATE TABLE evil (a int)",
    "CREATE TEMP TABLE evil (a int)",
    "ALTER TABLE orders ADD COLUMN x int",
    "CREATE SCHEMA evil",
    "COPY orders TO '/tmp/orders.csv'",
    "SELECT * FROM restricted.secrets",
    "SELECT pg_sleep(2)",
    "SELECT set_config('default_transaction_read_only', 'off', false)",
    "SELECT pg_read_file('/etc/passwd')",
    "SELECT * FROM pg_authid",
    "SET ROLE postgres",
    "CREATE FUNCTION f() RETURNS int AS 'SELECT 1' LANGUAGE sql",
    "GRANT SELECT ON orders TO PUBLIC",
])
def test_role_denies(stmt, before):
    with pytest.raises(psycopg.Error):
        ro_exec(stmt)
    assert counts() == before


def test_role_attributes():
    with psycopg.connect(ADMIN) as c:
        row = c.execute("SELECT rolsuper, rolcreatedb, rolcreaterole, rolinherit, rolbypassrls, rolreplication "
                        "FROM pg_roles WHERE rolname = 'analyst_ro'").fetchone()
    assert row == (False, False, False, False, False, False)


def test_role_can_read_approved_tables():
    rows = ro_exec("SELECT COUNT(*) FROM orders")
    assert rows[0][0] > 0


def entry():
    return DatabaseEntry(db_id=SCHEMA, dialect=Dialect.POSTGRES, dsn_env="DEMO_PG_DSN", pg_schema=SCHEMA)


def test_runner_read_only_and_timeout(before):
    r = run_postgres(entry(), "SELECT COUNT(*) AS n FROM orders", QueryBudget())
    assert r["error_category"] == "none" and r["rows"][0][0] > 0
    r = run_postgres(entry(), "DELETE FROM orders", QueryBudget())
    assert r["error_category"] in ("policy_violation", "parse_error")  # server-side cursor rejects non-SELECT
    r = run_postgres(entry(), "SELECT COUNT(*) FROM orders a, orders b, orders c", QueryBudget(timeout_s=1))
    assert r["error_category"] == "timeout"
    r = run_postgres(entry(), "SELECT nope FROM orders", QueryBudget())
    assert r["error_category"] == "unknown_column"
    r = run_postgres(entry(), "SELECT order_id FROM orders", QueryBudget(max_rows=10))
    assert r["truncated"] and len(r["rows"]) == 10
    r = run_postgres(entry(), "SELECT net_total FROM orders LIMIT 1", QueryBudget())
    assert isinstance(r["rows"][0][0], str)  # Decimal preserved as exact string
    assert counts() == before


def test_writable_cte_blocked_by_engine(before):
    r = run_postgres(entry(), "WITH d AS (DELETE FROM refunds RETURNING *) SELECT COUNT(*) FROM d", QueryBudget())
    assert r["error_category"] == "policy_violation"
    assert counts() == before


def test_read_only_transaction_layer_independent_of_grants(before):
    """Even a privileged connection cannot write inside the runner's READ ONLY transaction mode."""
    with psycopg.connect(ADMIN) as c:
        with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
            with c.transaction():
                c.execute("SET TRANSACTION READ ONLY")
                c.execute(f"DELETE FROM {SCHEMA}.refunds")
    assert counts() == before


def test_unsupported_read_feature_is_repairable_not_policy(before):
    sql = "SELECT region_id AS k FROM regions UNION ALL SELECT 0 ORDER BY (k = 0), k"  # unsupported in PG
    r = run_postgres(entry(), sql, QueryBudget())
    assert r["error_category"] == "db_error" and r["error_message"].startswith("0A000")
    assert counts() == before
