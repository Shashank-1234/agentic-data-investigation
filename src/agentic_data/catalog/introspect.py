"""Trusted-setup catalog introspection (SQLite PRAGMA / PostgreSQL information_schema).

Runs only from operator-controlled setup paths, never from model-issued SQL.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from agentic_data.catalog.glossary import load_descriptions, load_glossary
from agentic_data.execution.registry import DatabaseEntry, file_sha256
from agentic_data.types import Column, Dialect, ForeignKey, SchemaSnapshot, Table


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def introspect_sqlite(
    path: Path,
    db_id: str,
    descriptions: dict[str, dict[str, str]] | None = None,
    count_rows: bool = True,
) -> SchemaSnapshot:
    descriptions = descriptions or {}
    conn = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
    try:
        names = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        tables: list[Table] = []
        fks: list[ForeignKey] = []
        for name in names:
            cols = []
            tdesc = descriptions.get(name, {})
            for cid, cname, ctype, notnull, _dflt, pk in conn.execute(f"PRAGMA table_info({_quote(name)})"):
                cols.append(
                    Column(name=cname, type=ctype or "", nullable=not notnull, pk=bool(pk),
                           description=tdesc.get(cname))
                )
            groups: dict[int, list] = {}
            for row in conn.execute(f"PRAGMA foreign_key_list({_quote(name)})"):
                fid, _seq, ref_table, frm, to = row[0], row[1], row[2], row[3], row[4]
                groups.setdefault(fid, []).append((frm, to, ref_table))
            for items in groups.values():
                ref_table = items[0][2]
                ref_cols = []
                for frm, to, _ in items:
                    if to is None:  # FK to implicit primary key
                        pkc = [r[1] for r in conn.execute(f"PRAGMA table_info({_quote(ref_table)})") if r[5]]
                        to = pkc[0] if pkc else frm
                    ref_cols.append(to)
                fks.append(ForeignKey(table=name, columns=tuple(i[0] for i in items),
                                      ref_table=ref_table, ref_columns=tuple(ref_cols)))
            rc = None
            if count_rows:
                rc = conn.execute(f"SELECT COUNT(*) FROM {_quote(name)}").fetchone()[0]
            tables.append(Table(name=name, columns=tuple(cols), description=tdesc.get("__table__"),
                                row_count=rc))
    finally:
        conn.close()
    # Drop FKs that reference tables/columns that do not exist (BIRD has a few dangling ones).
    by_name = {t.name.lower(): t for t in tables}
    clean: list[ForeignKey] = []
    for fk in fks:
        rt = by_name.get(fk.ref_table.lower())
        if rt is None:
            continue
        if not all(rt.column(c) for c in fk.ref_columns):
            continue
        clean.append(fk.model_copy(update={"ref_table": rt.name}))
    snap = SchemaSnapshot(db_id=db_id, dialect=Dialect.SQLITE, schema_id="pending",
                          tables=tuple(tables), foreign_keys=tuple(clean),
                          data_snapshot_id=file_sha256(path)[:16])
    return snap.model_copy(update={"schema_id": snap.fingerprint()})


def introspect_postgres(dsn: str, db_id: str, schema: str = "public",
                        descriptions: dict[str, dict[str, str]] | None = None) -> SchemaSnapshot:
    import psycopg

    descriptions = descriptions or {}
    with psycopg.connect(dsn, autocommit=True) as conn:
        cur = conn.cursor()
        cur.execute(
            """SELECT c.table_name, c.column_name, c.data_type, c.is_nullable,
                      col_description(format('%%I.%%I', c.table_schema, c.table_name)::regclass,
                                      c.ordinal_position) AS descr,
                      obj_description(format('%%I.%%I', c.table_schema, c.table_name)::regclass,
                                      'pg_class') AS tdescr
               FROM information_schema.columns c
               JOIN information_schema.tables t
                 ON t.table_schema = c.table_schema AND t.table_name = c.table_name
               WHERE c.table_schema = %s AND t.table_type IN ('BASE TABLE', 'VIEW')
               ORDER BY c.table_name, c.ordinal_position""",
            (schema,),
        )
        cols_by_table: dict[str, list[Column]] = {}
        tdesc_by_table: dict[str, str | None] = {}
        rows = cur.fetchall()
        cur.execute(
            """SELECT kcu.table_name, kcu.column_name
               FROM information_schema.table_constraints tc
               JOIN information_schema.key_column_usage kcu
                 ON tc.constraint_name = kcu.constraint_name AND tc.table_schema = kcu.table_schema
               WHERE tc.constraint_type = 'PRIMARY KEY' AND tc.table_schema = %s""",
            (schema,),
        )
        pks = {(t, c) for t, c in cur.fetchall()}
        for tname, cname, dtype, nullable, descr, tdescr in rows:
            d = descriptions.get(tname, {})
            cols_by_table.setdefault(tname, []).append(
                Column(name=cname, type=dtype, nullable=nullable == "YES", pk=(tname, cname) in pks,
                       description=descr or d.get(cname))
            )
            tdesc_by_table[tname] = tdescr or d.get("__table__")
        cur.execute(
            """SELECT con.conname, cl.relname, att.attname, rcl.relname, ratt.attname
               FROM pg_constraint con
               JOIN pg_class cl ON cl.oid = con.conrelid
               JOIN pg_namespace ns ON ns.oid = cl.relnamespace
               JOIN pg_class rcl ON rcl.oid = con.confrelid
               JOIN LATERAL unnest(con.conkey, con.confkey) WITH ORDINALITY AS k(a, b, ord) ON true
               JOIN pg_attribute att ON att.attrelid = con.conrelid AND att.attnum = k.a
               JOIN pg_attribute ratt ON ratt.attrelid = con.confrelid AND ratt.attnum = k.b
               WHERE con.contype = 'f' AND ns.nspname = %s
               ORDER BY con.conname, k.ord""",
            (schema,),
        )
        fk_groups: dict[str, list] = {}
        for conname, t, c, rt, rc in cur.fetchall():
            fk_groups.setdefault(conname, []).append((t, c, rt, rc))
        tables = []
        for tname in sorted(cols_by_table):
            cur.execute(f'SELECT COUNT(*) FROM "{schema}"."{tname}"')
            tables.append(Table(name=tname, columns=tuple(cols_by_table[tname]),
                                description=tdesc_by_table.get(tname), row_count=cur.fetchone()[0]))
    fks = tuple(
        ForeignKey(table=g[0][0], columns=tuple(x[1] for x in g), ref_table=g[0][2],
                   ref_columns=tuple(x[3] for x in g))
        for g in fk_groups.values()
    )
    snap = SchemaSnapshot(db_id=db_id, dialect=Dialect.POSTGRES, schema_id="pending",
                          tables=tuple(tables), foreign_keys=fks)
    return snap.model_copy(update={"schema_id": snap.fingerprint()})


def snapshot_for_entry(entry: DatabaseEntry, descriptions: dict | None = None) -> SchemaSnapshot:
    if descriptions is None:
        descriptions = load_descriptions(entry.descriptions_path)
    if entry.dialect == Dialect.SQLITE:
        assert entry.path is not None
        snap = introspect_sqlite(entry.path, entry.db_id, descriptions)
    else:
        snap = introspect_postgres(entry.dsn(), entry.db_id, entry.pg_schema, descriptions)
    if entry.allowed_tables:
        allowed = {t.lower() for t in entry.allowed_tables}
        snap = snap.model_copy(update={
            "tables": tuple(t for t in snap.tables if t.name.lower() in allowed),
            "foreign_keys": tuple(f for f in snap.foreign_keys
                                  if f.table.lower() in allowed and f.ref_table.lower() in allowed),
        })
    if entry.column_allow:
        new_tables = []
        for t in snap.tables:
            cols = entry.column_allow.get(t.name)
            if cols:
                keep = {c.lower() for c in cols}
                t = t.model_copy(update={"columns": tuple(c for c in t.columns if c.name.lower() in keep)})
            new_tables.append(t)
        snap = snap.model_copy(update={"tables": tuple(new_tables)})
    if entry.glossary_path:
        snap = snap.model_copy(update={"glossary": tuple(load_glossary(entry.glossary_path))})
    if entry.snapshot_id:
        snap = snap.model_copy(update={"data_snapshot_id": entry.snapshot_id})
    return snap
