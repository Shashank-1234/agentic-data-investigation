"""Load the synthetic commerce scenarios into PostgreSQL and create the read-only analyst role.

Trusted operator setup only. Requires:
  PG_ADMIN_DSN          admin connection (e.g. postgresql://postgres:<pw>@localhost:5432/demo)
  DEMO_PG_RO_PASSWORD   password for the read-only role (never committed)

Role hardening (validated by tests/test_postgres_security.py with direct negative tests):
  * LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS
  * no CREATE on any schema, no TEMP on the database, CONNECT only to this database
  * USAGE + SELECT only on the scenario schemas; default_transaction_read_only = on
  * statement/lock/idle timeouts at role level; EXECUTE revoked on sleep/advisory-lock functions
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

ROLE = "analyst_ro"
SCENARIOS = ["commerce_volume_west", "commerce_discount_electronics"]
REVOKE_FUNCS = [
    "pg_sleep(double precision)", "pg_sleep_for(interval)", "pg_sleep_until(timestamp with time zone)",
    "pg_advisory_lock(bigint)", "pg_advisory_xact_lock(bigint)", "pg_try_advisory_lock(bigint)",
    "set_config(text, text, boolean)", "pg_terminate_backend(integer, bigint)",
    "pg_cancel_backend(integer)", "pg_reload_conf()",
]


def main() -> None:
    import psycopg
    from psycopg import sql

    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures", type=Path, default=Path("data/fixtures/commerce"))
    args = ap.parse_args()
    admin_dsn = os.environ["PG_ADMIN_DSN"]
    ro_pw = os.environ["DEMO_PG_RO_PASSWORD"]
    with psycopg.connect(admin_dsn, autocommit=True) as conn:
        cur = conn.cursor()
        dbname = cur.execute("SELECT current_database()").fetchone()[0]
        for sc in SCENARIOS:
            cur.execute((args.fixtures / f"{sc}.pg.sql").read_text())
            print(f"loaded {sc}")
        exists = cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (ROLE,)).fetchone()
        if not exists:
            cur.execute(sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(sql.Identifier(ROLE), sql.Literal(ro_pw)))
        else:
            cur.execute(sql.SQL("ALTER ROLE {} PASSWORD {}").format(sql.Identifier(ROLE), sql.Literal(ro_pw)))
        r = sql.Identifier(ROLE)
        db = sql.Identifier(dbname)
        stmts = [
            sql.SQL("ALTER ROLE {} NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS CONNECTION LIMIT 20").format(r),
            sql.SQL("REVOKE ALL ON DATABASE {} FROM PUBLIC").format(db),
            sql.SQL("REVOKE TEMPORARY ON DATABASE {} FROM PUBLIC").format(db),
            sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(db, r),
            sql.SQL("REVOKE CREATE ON SCHEMA public FROM PUBLIC"),
            sql.SQL("REVOKE ALL ON SCHEMA public FROM {}").format(r),
            sql.SQL("ALTER ROLE {} SET default_transaction_read_only = on").format(r),
            sql.SQL("ALTER ROLE {} SET statement_timeout = '5s'").format(r),
            sql.SQL("ALTER ROLE {} SET lock_timeout = '1s'").format(r),
            sql.SQL("ALTER ROLE {} SET idle_in_transaction_session_timeout = '10s'").format(r),
            sql.SQL("ALTER ROLE {} SET search_path = ''").format(r),
        ]
        for sc in SCENARIOS:
            s = sql.Identifier(sc)
            stmts += [
                sql.SQL("REVOKE ALL ON SCHEMA {} FROM PUBLIC").format(s),
                sql.SQL("GRANT USAGE ON SCHEMA {} TO {}").format(s, r),
                sql.SQL("REVOKE ALL ON ALL TABLES IN SCHEMA {} FROM {}").format(s, r),
                sql.SQL("GRANT SELECT ON ALL TABLES IN SCHEMA {} TO {}").format(s, r),
            ]
        for f in REVOKE_FUNCS:
            stmts.append(sql.SQL("REVOKE EXECUTE ON FUNCTION " + f + " FROM PUBLIC"))
        for st in stmts:
            cur.execute(st)
        # A private schema the role must NOT be able to read (negative test target).
        cur.execute("CREATE SCHEMA IF NOT EXISTS restricted")
        cur.execute("REVOKE ALL ON SCHEMA restricted FROM PUBLIC")
        cur.execute("CREATE TABLE IF NOT EXISTS restricted.secrets (token text)")
        cur.execute("TRUNCATE restricted.secrets")
        cur.execute("INSERT INTO restricted.secrets VALUES ('do-not-leak')")
        print(f"role {ROLE} configured on database {dbname}")


if __name__ == "__main__":
    main()
