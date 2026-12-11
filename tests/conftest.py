import os
import sqlite3
import stat
from pathlib import Path

import pytest

from agentic_data.catalog.introspect import introspect_sqlite
from agentic_data.execution.executor import SafeExecutor
from agentic_data.execution.registry import DatabaseEntry, DatabaseRegistry, file_sha256
from agentic_data.types import Dialect


def make_toy_db(path: Path) -> Path:
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, name TEXT, region TEXT, email TEXT);
        CREATE TABLE orders (order_id INTEGER PRIMARY KEY,
                             customer_id INTEGER REFERENCES customers(customer_id),
                             order_date TEXT, net_total REAL);
        CREATE TABLE secrets (token TEXT);
        INSERT INTO customers VALUES (1,'Ann','West','a@x'),(2,'Bob','East','b@x'),(3,'Cy','West',NULL);
        INSERT INTO orders VALUES (1,1,'2024-10-03',10.0),(2,1,'2024-11-04',20.0),
                                  (3,2,'2024-11-05',5.5),(4,3,'2024-10-30',NULL);
        INSERT INTO secrets VALUES ('s3cr3t');
        WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n WHERE x < 2000)
        INSERT INTO orders SELECT 100 + x, 1 + (x % 3), '2024-09-01', 1.0 FROM n;
        """
    )
    conn.commit()
    conn.close()
    os.chmod(path, stat.S_IRUSR | stat.S_IRGRP)
    return path


@pytest.fixture()
def toy_db(tmp_path) -> Path:
    return make_toy_db(tmp_path / "toy.sqlite")


@pytest.fixture()
def toy_executor(toy_db):
    entry = DatabaseEntry(
        db_id="toy",
        dialect=Dialect.SQLITE,
        path=toy_db,
        snapshot_id=file_sha256(toy_db)[:16],
        allowed_tables=("customers", "orders"),
        column_allow={"customers": ("customer_id", "name", "region")},
    )
    reg = DatabaseRegistry([entry])
    snap = introspect_sqlite(toy_db, "toy")
    return SafeExecutor(reg, {"toy": snap}), entry
