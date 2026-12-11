"""Hand-authored invariants for the synthetic commerce generator."""

import hashlib
import sqlite3
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
from fixtures.commerce import generate as gen  # noqa: E402


@pytest.fixture(scope="module")
def dbs(tmp_path_factory):
    out = tmp_path_factory.mktemp("commerce")
    paths = {}
    for sc in gen.SCENARIOS:
        data = gen.generate(sc)
        p = out / f"{sc}.sqlite"
        gen.write_sqlite(data, p)
        paths[sc] = (p, data)
    return paths


def py_monthly_net(data, month):
    tot = Decimal("0")
    for o in data.tables["orders"]:
        if o[3] == "completed" and o[2].startswith(f"2025-{month:02d}"):
            tot += Decimal(str(o[6]))
    return tot


def test_deterministic_generation():
    a = gen.generate("volume_west")
    b = gen.generate("volume_west")
    h = lambda d: hashlib.sha256(repr(d.tables).encode()).hexdigest()  # noqa: E731
    assert h(a) == h(b)


def test_scenarios_share_history_before_november(dbs):
    a = dbs["volume_west"][1].tables["orders"]
    b = dbs["discount_electronics"][1].tables["orders"]
    pre_a = [o for o in a if o[2] < "2025-11-01"]
    pre_b = [o for o in b if o[2] < "2025-11-01"]
    assert pre_a == pre_b


@pytest.mark.parametrize("sc", gen.SCENARIOS)
def test_sql_matches_python_net_revenue(dbs, sc):
    path, data = dbs[sc]
    conn = sqlite3.connect(path)
    for m in (10, 11):
        sql_val = conn.execute(
            "SELECT ROUND(SUM(net_total), 2) FROM orders WHERE status='completed' "
            "AND order_date >= ? AND order_date < ?",
            (f"2025-{m:02d}-01", f"2025-{m + 1:02d}-01")).fetchone()[0]
        assert Decimal(str(sql_val)) == py_monthly_net(data, m)
    conn.close()


@pytest.mark.parametrize("sc", gen.SCENARIOS)
def test_item_and_order_totals_consistent(dbs, sc):
    conn = sqlite3.connect(dbs[sc][0])
    bad = conn.execute(
        """SELECT COUNT(*) FROM orders o JOIN (SELECT order_id, ROUND(SUM(line_net),2) s,
             ROUND(SUM(discount_amount),2) d FROM order_items GROUP BY order_id) i USING(order_id)
           WHERE ABS(o.net_total - i.s) > 0.005 OR ABS(o.discount_total - i.d) > 0.005
              OR ABS(o.gross_total - o.discount_total - o.net_total) > 0.005""").fetchone()[0]
    assert bad == 0
    orphan = conn.execute("SELECT COUNT(*) FROM refunds r LEFT JOIN orders o USING(order_id) "
                          "WHERE o.order_id IS NULL OR o.status <> 'completed'").fetchone()[0]
    assert orphan == 0
    conn.close()


@pytest.mark.parametrize("sc", gen.SCENARIOS)
def test_region_contributions_reconcile(dbs, sc):
    conn = sqlite3.connect(dbs[sc][0])
    rows = conn.execute(
        """SELECT r.region_name,
                  SUM(CASE WHEN o.order_date LIKE '2025-11%' THEN o.net_total ELSE 0 END)
                - SUM(CASE WHEN o.order_date LIKE '2025-10%' THEN o.net_total ELSE 0 END)
           FROM orders o JOIN customers c ON c.customer_id = o.customer_id
           JOIN regions r ON r.region_id = c.region_id
           WHERE o.status = 'completed' GROUP BY r.region_name""").fetchall()
    data = dbs[sc][1]
    total = py_monthly_net(data, 11) - py_monthly_net(data, 10)
    assert sum(Decimal(str(round(v, 2))) for _, v in rows) == total
    conn.close()


def test_seeded_drivers_differ(dbs):
    def by_region(sc):
        conn = sqlite3.connect(dbs[sc][0])
        out = dict(conn.execute(
            """SELECT r.region_name, SUM(CASE WHEN order_date LIKE '2025-11%' THEN 1 ELSE 0 END) * 1.0
                      / SUM(CASE WHEN order_date LIKE '2025-10%' THEN 1 ELSE 0 END)
               FROM orders o JOIN customers c USING(customer_id) JOIN regions r USING(region_id)
               WHERE status='completed' GROUP BY 1""").fetchall())
        conn.close()
        return out
    a, b = by_region("volume_west"), by_region("discount_electronics")
    assert a["West"] < 0.7 and all(v > 0.85 for k, v in a.items() if k != "West")
    assert all(v > 0.9 for v in b.values())
