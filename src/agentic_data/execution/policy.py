"""SQLGlot AST policy gate.

This is one defensive layer, not the security boundary: the SQLite authorizer / read-only URI and
the PostgreSQL role grants + read-only transaction enforce the same rules at the engine.
The gate fails closed on anything it cannot classify.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.errors import OptimizeError, ParseError, SqlglotError
from sqlglot.optimizer.qualify import qualify

from agentic_data.types import Dialect, ErrorCategory, SchemaSnapshot

# Statement roots we accept: a single query expression.
_ALLOWED_ROOTS = (exp.Select, exp.Union, exp.Intersect, exp.Except, exp.Subquery)

# Any of these anywhere in the tree is a hard policy violation.
_FORBIDDEN_NODES: tuple[type[exp.Expression], ...] = tuple(
    t
    for t in (getattr(exp, n, None) for n in (
        "Insert",
        "Update",
        "Delete",
        "Merge",
        "Create",
        "Drop",
        "Alter",
        "TruncateTable",
        "Command",
        "Pragma",
        "Attach",
        "Detach",
        "Copy",
        "Set",
        "Transaction",
        "Commit",
        "Rollback",
        "Use",
        "Grant",
        "Revoke",
        "Lock",
        "Into",
        "LoadData",
        "Analyze",
        "Describe",
        "Kill",
    ))
    if t is not None
)

# Function names SQLGlot does not model (exp.Anonymous) that are allowed. Everything else
# unmodelled is rejected (fail closed). Typed SQLGlot functions are allowed unless denied below.
_SAFE_ANONYMOUS: dict[Dialect, frozenset[str]] = {
    Dialect.SQLITE: frozenset(
        {
            "strftime", "julianday", "date", "time", "datetime", "unixepoch", "printf", "format",
            "instr", "ifnull", "nullif", "iif", "total", "group_concat", "char", "unicode",
            "hex", "quote", "sign", "trim", "ltrim", "rtrim", "replace", "substr", "substring",
            "typeof", "likely", "unlikely", "glob", "like", "zeroblob", "cast",
        }
    ),
    Dialect.POSTGRES: frozenset(
        {
            "date_trunc", "date_part", "to_char", "to_date", "to_timestamp", "make_date",
            "age", "justify_days", "width_bucket", "initcap", "split_part", "btrim", "nullif",
            "coalesce", "greatest", "least", "round", "trunc", "string_agg", "array_agg",
            "percentile_cont", "percentile_disc", "generate_series", "extract", "format",
        }
    ),
}

# Typed or anonymous functions denied regardless of dialect (side effects, sleeps, file / network
# access, session/config access, extension loading).
_DENIED_FUNCTION_NAMES = frozenset(
    {
        "load_extension", "readfile", "writefile", "edit", "fts3_tokenizer", "sqlite_version",
        "pg_sleep", "pg_sleep_for", "pg_sleep_until", "pg_read_file", "pg_read_binary_file",
        "pg_ls_dir", "pg_stat_file", "lo_import", "lo_export", "lo_get", "dblink", "dblink_exec",
        "set_config", "current_setting", "pg_terminate_backend", "pg_cancel_backend",
        "pg_reload_conf", "pg_advisory_lock", "pg_advisory_xact_lock", "pg_try_advisory_lock",
        "nextval", "setval", "currval", "txid_current", "query_to_xml", "version",
        "current_user", "session_user", "inet_server_addr", "random", "randomblob",
    }
)

_SYSTEM_SCHEMAS = frozenset({"pg_catalog", "information_schema", "pg_toast", "sqlite_temp"})
_SYSTEM_TABLE_PREFIXES = ("sqlite_", "pg_")


@dataclass
class PolicyDecision:
    allowed: bool
    category: ErrorCategory = ErrorCategory.NONE
    message: str = ""
    tables: set[str] = field(default_factory=set)
    canonical_sql: str | None = None

    @classmethod
    def deny(cls, category: ErrorCategory, message: str) -> PolicyDecision:
        return cls(False, category, message)


@dataclass
class TablePermission:
    """Allowed table plus optional allowlist of columns (None = all catalog columns)."""

    name: str
    columns: frozenset[str] | None = None


class SqlPolicy:
    def __init__(
        self,
        dialect: Dialect,
        snapshot: SchemaSnapshot,
        permissions: dict[str, TablePermission] | None = None,
    ) -> None:
        self.dialect = dialect
        self.snapshot = snapshot
        if permissions is None:
            permissions = {t.name.lower(): TablePermission(t.name) for t in snapshot.tables}
        self.permissions = {k.lower(): v for k, v in permissions.items()}

    # ------------------------------------------------------------------ public
    def validate(self, sql: str) -> PolicyDecision:
        if not sql or not sql.strip():
            return PolicyDecision.deny(ErrorCategory.PARSE, "empty SQL")
        try:
            statements = [s for s in sqlglot.parse(sql, read=self.dialect.value) if s is not None]
        except ParseError as e:
            return PolicyDecision.deny(ErrorCategory.PARSE, _short(e))
        except SqlglotError as e:  # tokenizer errors etc.
            return PolicyDecision.deny(ErrorCategory.PARSE, _short(e))
        if len(statements) != 1:
            return PolicyDecision.deny(
                ErrorCategory.POLICY, f"exactly one statement allowed, got {len(statements)}"
            )
        tree = statements[0]
        if not isinstance(tree, _ALLOWED_ROOTS):
            return PolicyDecision.deny(
                ErrorCategory.POLICY, f"statement type {type(tree).__name__} not allowed"
            )
        for node in tree.walk():
            if isinstance(node, _FORBIDDEN_NODES):
                return PolicyDecision.deny(
                    ErrorCategory.POLICY, f"forbidden construct {type(node).__name__}"
                )
            if isinstance(node, exp.Select) and (node.args.get("locks") or node.args.get("into")):
                return PolicyDecision.deny(ErrorCategory.POLICY, "locking or SELECT INTO not allowed")
            if isinstance(node, exp.Func):
                denial = self._check_function(node)
                if denial:
                    return denial
            if isinstance(node, exp.Placeholder) or isinstance(node, exp.Parameter):
                return PolicyDecision.deny(ErrorCategory.POLICY, "parameters/placeholders not allowed")

        cte_names = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
        shadowed = cte_names & {t.name.lower() for t in self.snapshot.tables}
        if shadowed:
            # A CTE named like a stored table makes table references ambiguous; fail closed.
            return PolicyDecision.deny(
                ErrorCategory.POLICY, f"CTE name shadows a table: {sorted(shadowed)[0]}"
            )
        tables: set[str] = set()
        for t in tree.find_all(exp.Table):
            name = t.name
            if not name:
                # table-valued function, e.g. generate_series(...) in FROM
                if isinstance(t.this, exp.Func):
                    continue
                return PolicyDecision.deny(ErrorCategory.POLICY, "unsupported table expression")
            lname = name.lower()
            schema = (t.db or "").lower()
            catalog = (t.catalog or "").lower()
            if schema in _SYSTEM_SCHEMAS or catalog or lname.startswith(_SYSTEM_TABLE_PREFIXES):
                return PolicyDecision.deny(ErrorCategory.POLICY, f"system/catalog access: {t.sql()}")
            if schema and schema not in {"main", "public"}:
                return PolicyDecision.deny(ErrorCategory.POLICY, f"schema not allowed: {schema}")
            if lname in cte_names and not schema:
                continue
            if lname not in self.permissions:
                if self.snapshot.table(name) is not None:
                    return PolicyDecision.deny(ErrorCategory.POLICY, f"table not authorized: {name}")
                return PolicyDecision.deny(ErrorCategory.UNKNOWN_TABLE, f"unknown table: {name}")
            tables.add(self.permissions[lname].name)

        col_decision = self._check_columns(tree)
        if col_decision is not None:
            return col_decision
        return PolicyDecision(
            True, tables=tables, canonical_sql=tree.sql(dialect=self.dialect.value)
        )

    # ----------------------------------------------------------------- helpers
    def _check_function(self, node: exp.Func) -> PolicyDecision | None:
        if isinstance(node, exp.Anonymous):
            fname = str(node.this).lower()
            if fname in _DENIED_FUNCTION_NAMES:
                return PolicyDecision.deny(ErrorCategory.POLICY, f"function not allowed: {fname}")
            if fname not in _SAFE_ANONYMOUS[self.dialect]:  # fail closed, but a typo is repairable
                return PolicyDecision.deny(ErrorCategory.UNKNOWN_FUNCTION,
                                           f"unknown or unsupported function: {fname}")
            return None
        fname = node.sql_name().lower()
        if fname in _DENIED_FUNCTION_NAMES or type(node).__name__.lower() in _DENIED_FUNCTION_NAMES:
            return PolicyDecision.deny(ErrorCategory.POLICY, f"function not allowed: {fname}")
        if isinstance(node, (exp.Rand,)):
            return PolicyDecision.deny(ErrorCategory.POLICY, "non-deterministic function not allowed")
        return None

    def _sqlglot_schema(self) -> dict[str, dict[str, str]]:
        return {
            t.name: {c.name: (c.type or "TEXT") for c in t.columns} for t in self.snapshot.tables
        }

    def _check_columns(self, tree: exp.Expression) -> PolicyDecision | None:
        restricted = {k: p for k, p in self.permissions.items() if p.columns is not None}
        try:
            qualified = qualify(
                tree.copy(),
                schema=self._sqlglot_schema(),
                dialect=self.dialect.value,
                validate_qualify_columns=True,
                quote_identifiers=False,
                identify=False,
            )
        except OptimizeError as e:
            msg = _short(e)
            if "column" in msg.lower():
                return PolicyDecision.deny(ErrorCategory.UNKNOWN_COLUMN, msg)
            if restricted:
                return PolicyDecision.deny(ErrorCategory.POLICY, f"cannot resolve columns: {msg}")
            return None  # engine-level checks remain authoritative
        except Exception as e:  # noqa: BLE001 - qualify can raise arbitrary errors on odd SQL
            if restricted:
                return PolicyDecision.deny(ErrorCategory.POLICY, f"cannot resolve columns: {_short(e)}")
            return None
        if not restricted:
            return None
        alias_to_table: dict[str, str] = {}
        for t in qualified.find_all(exp.Table):
            if t.name:
                alias_to_table[(t.alias_or_name).lower()] = t.name.lower()
        for col in qualified.find_all(exp.Column):
            tbl = alias_to_table.get((col.table or "").lower())
            if tbl and tbl in restricted:
                allowed = restricted[tbl].columns or frozenset()
                if col.name.lower() not in {c.lower() for c in allowed}:
                    return PolicyDecision.deny(
                        ErrorCategory.POLICY, f"column not authorized: {tbl}.{col.name}"
                    )
        return None


def _short(e: Exception, n: int = 300) -> str:
    return " ".join(str(e).split())[:n]
