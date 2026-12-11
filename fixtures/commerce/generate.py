"""Deterministic synthetic commerce database generator (public demo data; no real records).

Scenarios share schema, seed and Jan-Oct data; they differ only in the seeded November driver:
  * volume_west:          November order volume in the West region drops ~40%; prices/discounts stable.
  * discount_electronics: November discounts on Electronics rise sharply in every region; volume stable.

Monetary values are generated in integer cents and stored as NUMERIC(12,2) (PostgreSQL) /
REAL rounded to cents (SQLite). Dates are calendar DATEs (no time zone). Agent-visible metadata
never names the seeded driver.

Usage: python fixtures/commerce/generate.py --out data/fixtures/commerce
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sqlite3
import stat
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

SCHEMA_VERSION = "commerce-v1"
YEAR = 2025
N_ORDERS = 10_000
REGIONS = ["North", "South", "East", "West", "Central"]
REGION_WEIGHTS = [0.18, 0.20, 0.22, 0.24, 0.16]
SEGMENTS = ["consumer", "small_business", "enterprise"]
CATEGORIES = {
    "Electronics": (8_000, 60_000),
    "Home": (2_000, 15_000),
    "Apparel": (1_500, 9_000),
    "Sports": (2_500, 20_000),
    "Books": (800, 4_000),
}
SCENARIOS = ("volume_west", "discount_electronics")

DDL = {
    "regions": "CREATE TABLE regions (region_id INTEGER PRIMARY KEY, region_name TEXT NOT NULL)",
    "customers": ("CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, region_id INTEGER NOT NULL "
                  "REFERENCES regions(region_id), segment TEXT NOT NULL, signup_date DATE NOT NULL)"),
    "products": ("CREATE TABLE products (product_id INTEGER PRIMARY KEY, product_name TEXT NOT NULL, "
                 "category TEXT NOT NULL, list_price NUMERIC(12,2) NOT NULL)"),
    "orders": ("CREATE TABLE orders (order_id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL "
               "REFERENCES customers(customer_id), order_date DATE NOT NULL, status TEXT NOT NULL, "
               "gross_total NUMERIC(12,2) NOT NULL, discount_total NUMERIC(12,2) NOT NULL, "
               "net_total NUMERIC(12,2) NOT NULL)"),
    "order_items": ("CREATE TABLE order_items (order_item_id INTEGER PRIMARY KEY, order_id INTEGER NOT NULL "
                    "REFERENCES orders(order_id), product_id INTEGER NOT NULL REFERENCES products(product_id), "
                    "quantity INTEGER NOT NULL, unit_price NUMERIC(12,2) NOT NULL, "
                    "discount_amount NUMERIC(12,2) NOT NULL, line_net NUMERIC(12,2) NOT NULL)"),
    "refunds": ("CREATE TABLE refunds (refund_id INTEGER PRIMARY KEY, order_id INTEGER NOT NULL "
                "REFERENCES orders(order_id), refund_date DATE NOT NULL, amount NUMERIC(12,2) NOT NULL)"),
}
TABLE_ORDER = ["regions", "customers", "products", "orders", "order_items", "refunds"]
INDEXES = [
    "CREATE INDEX idx_orders_date ON orders(order_date)",
    "CREATE INDEX idx_orders_customer ON orders(customer_id)",
    "CREATE INDEX idx_items_order ON order_items(order_id)",
    "CREATE INDEX idx_refunds_date ON refunds(refund_date)",
]


@dataclass
class Data:
    tables: dict[str, list[tuple]]


def _month_days(m: int) -> int:
    nxt = date(YEAR + (m == 12), m % 12 + 1, 1)
    return (nxt - date(YEAR, m, 1)).days


def generate(scenario: str, seed: int = 20251201) -> Data:
    assert scenario in SCENARIOS
    rng = random.Random(seed)  # identical stream across scenarios until November adjustments
    regions = [(i + 1, n) for i, n in enumerate(REGIONS)]
    customers = []
    for cid in range(1, 2001):
        rid = rng.choices(range(1, 6), REGION_WEIGHTS)[0]
        seg = rng.choices(SEGMENTS, [0.7, 0.22, 0.08])[0]
        signup = date(2023, 1, 1) + timedelta(days=rng.randrange(0, 900))
        customers.append((cid, rid, seg, signup.isoformat()))
    cust_by_region: dict[int, list[int]] = {r: [] for r in range(1, 6)}
    for c in customers:
        cust_by_region[c[1]].append(c[0])
    products = []
    pid = 1
    for cat, (lo, hi) in CATEGORIES.items():
        for j in range(12):
            products.append((pid, f"{cat} item {j + 1:02d}", cat, rng.randrange(lo, hi) // 100 * 100 + 99))
            pid += 1
    prod_by_cat: dict[str, list[tuple]] = {}
    for p in products:
        prod_by_cat.setdefault(p[2], []).append(p)

    # monthly order counts: mild seasonality, total ~N_ORDERS
    season = [0.075, 0.07, 0.08, 0.08, 0.085, 0.08, 0.08, 0.085, 0.085, 0.09, 0.09, 0.10]
    month_counts = [round(N_ORDERS * s) for s in season]

    orders, items, refunds = [], [], []
    oid, iid, rfid = 1, 1, 1
    for m in range(1, 13):
        n = month_counts[m - 1]
        days = _month_days(m)
        for _ in range(n):
            rid = rng.choices(range(1, 6), REGION_WEIGHTS)[0]
            # Scenario A: drop ~40% of November West orders (decision drawn from a separate RNG so
            # the main stream stays aligned with the other scenario).
            drop_draw = random.Random(seed * 31 + oid).random()
            cust = rng.choice(cust_by_region[rid])
            d = date(YEAR, m, 1 + rng.randrange(days))
            n_items = rng.choices([1, 2, 3, 4], [0.4, 0.3, 0.2, 0.1])[0]
            lines = []
            for _ in range(n_items):
                cat = rng.choices(list(CATEGORIES), [0.25, 0.25, 0.2, 0.18, 0.12])[0]
                p = rng.choice(prod_by_cat[cat])
                qty = rng.choices([1, 2, 3], [0.75, 0.2, 0.05])[0]
                disc_rate = rng.choices([0.0, 0.05, 0.10], [0.7, 0.2, 0.1])[0]
                if scenario == "discount_electronics" and m == 11 and cat == "Electronics":
                    disc_rate = 0.35
                unit = p[3]
                gross = unit * qty
                disc = round(gross * disc_rate)
                lines.append((p[0], qty, unit, disc, gross - disc))
            status = rng.choices(["completed", "cancelled"], [0.96, 0.04])[0]
            refund_draw = rng.random()
            refund_days = rng.randrange(3, 25)
            refund_frac = rng.choice([0.25, 0.5, 1.0])
            if scenario == "volume_west" and m == 11 and rid == 4 and drop_draw < 0.40:
                continue  # order never happened in this scenario
            gross_total = sum(x[2] * x[1] for x in lines)
            disc_total = sum(x[3] for x in lines)
            net_total = gross_total - disc_total
            orders.append((oid, cust, d.isoformat(), status, gross_total, disc_total, net_total))
            for (p_id, qty, unit, disc, line_net) in lines:
                items.append((iid, oid, p_id, qty, unit, disc, line_net))
                iid += 1
            if status == "completed" and refund_draw < 0.03:
                rd = d + timedelta(days=refund_days)
                if rd.year == YEAR:
                    refunds.append((rfid, oid, rd.isoformat(), round(net_total * refund_frac)))
                    rfid += 1
            oid += 1
    cents = lambda v: round(v / 100, 2)  # noqa: E731
    return Data({
        "regions": regions,
        "customers": customers,
        "products": [(p[0], p[1], p[2], cents(p[3])) for p in products],
        "orders": [(o[0], o[1], o[2], o[3], cents(o[4]), cents(o[5]), cents(o[6])) for o in orders],
        "order_items": [(i[0], i[1], i[2], i[3], cents(i[4]), cents(i[5]), cents(i[6])) for i in items],
        "refunds": [(r[0], r[1], r[2], cents(r[3])) for r in refunds],
    })


def write_sqlite(data: Data, path: Path) -> None:
    if path.exists():
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    for t in TABLE_ORDER:
        conn.execute(DDL[t])
    for t in TABLE_ORDER:
        rows = data.tables[t]
        conn.executemany(f"INSERT INTO {t} VALUES ({','.join('?' * len(rows[0]))})", rows)
    for ix in INDEXES:
        conn.execute(ix)
    conn.commit()
    conn.execute("VACUUM")
    conn.close()
    os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)


def _pg_literal(v) -> str:
    if v is None:
        return "NULL"
    if isinstance(v, (int, float)):
        return repr(v)
    return "'" + str(v).replace("'", "''") + "'"


def write_postgres_sql(data: Data, path: Path, schema: str) -> None:
    """Load script for one scenario schema (each scenario = one PG schema = one immutable snapshot)."""
    with open(path, "w") as f:
        f.write(f"DROP SCHEMA IF EXISTS {schema} CASCADE;\nCREATE SCHEMA {schema};\nSET search_path TO {schema};\n")
        for t in TABLE_ORDER:
            f.write(DDL[t] + ";\n")
        for t in TABLE_ORDER:
            rows = data.tables[t]
            for i in range(0, len(rows), 1000):
                chunk = rows[i:i + 1000]
                vals = ",\n".join("(" + ",".join(_pg_literal(v) for v in r) + ")" for r in chunk)
                f.write(f"INSERT INTO {t} VALUES\n{vals};\n")
        for ix in INDEXES:
            f.write(ix.replace("idx_", f"idx_{schema}_") + ";\n")
        f.write("ANALYZE;\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/fixtures/commerce"))
    ap.add_argument("--seed", type=int, default=20251201)
    args = ap.parse_args()
    summary = {}
    for sc in SCENARIOS:
        data = generate(sc, args.seed)
        db_id = f"commerce_{sc}"
        write_sqlite(data, args.out / f"{db_id}.sqlite")
        write_postgres_sql(data, args.out / f"{db_id}.pg.sql", db_id)
        summary[db_id] = {t: len(r) for t, r in data.tables.items()}
    (args.out / "generation.json").write_text(json.dumps(
        {"schema_version": SCHEMA_VERSION, "seed": args.seed, "counts": summary}, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
