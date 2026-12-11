"""Deterministic verification of numeric claims against evidence records.

Claims are typed expressions over cells of immutable evidence; the verifier recomputes every value
with Decimal arithmetic and rejects anything it cannot reproduce. Rendered answers substitute
verified values for ``{claim_id}`` placeholders; bare numbers in model prose are stripped.

A valid evidence pointer establishes traceability, not semantic correctness.
"""

from __future__ import annotations

import re
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

from pydantic import BaseModel

from agentic_data.agent.schemas import CellRef, ClaimSpec
from agentic_data.analysis.evidence import EvidenceRegistry

ARITY = {"value": (1, 1), "sum": (1, 50), "difference": (2, 2), "ratio": (2, 2), "pct_change": (2, 2)}


class VerifiedClaim(BaseModel):
    claim_id: str
    label: str
    expression: str
    value: str | None  # exact decimal string, None if rejected
    display: str | None
    unit: str | None
    period: str | None
    evidence_ids: list[str]
    verified: bool
    reason: str | None = None
    operands: list[str] = []


class ClaimError(Exception):
    pass


def _num(v: Any) -> Decimal:
    if v is None:
        raise ClaimError("null value")
    if isinstance(v, bool):
        raise ClaimError("boolean is not numeric")
    try:
        d = Decimal(str(v))
    except (InvalidOperation, ValueError):
        raise ClaimError(f"non-numeric value {str(v)[:30]!r}") from None
    if not d.is_finite():
        raise ClaimError("non-finite value")
    return d


def _eq(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    try:
        return Decimal(str(a)) == Decimal(str(b))
    except (InvalidOperation, ValueError):
        return str(a).strip().lower() == str(b).strip().lower()


def resolve_cell(ref: CellRef, registry: EvidenceRegistry) -> Decimal:
    ev = registry.get(ref.evidence_id)
    if ev is None:
        raise ClaimError(f"unknown evidence {ref.evidence_id}")
    cols = [c.lower() for c in ev.columns]
    if ref.column.lower() not in cols:
        raise ClaimError(f"column {ref.column!r} not in evidence {ref.evidence_id}")
    ci = cols.index(ref.column.lower())
    if ref.aggregate == "sum_column":
        if ev.truncated:
            raise ClaimError("cannot aggregate a truncated preview")
        rows = ev.rows
        if ref.row_key:
            rows = tuple(r for r in rows if _row_match(r, cols, ref.row_filter()))
        if not rows:
            raise ClaimError("no rows to aggregate")
        return sum((_num(r[ci]) for r in rows), Decimal("0"))
    if ref.row_key:
        matches = [r for r in ev.rows if _row_match(r, cols, ref.row_filter())]
        if len(matches) != 1:
            if not matches and ev.truncated:
                raise ClaimError("row not in truncated preview")
            raise ClaimError(f"row selector matched {len(matches)} rows")
        return _num(matches[0][ci])
    if len(ev.rows) != 1 or ev.truncated:
        raise ClaimError("cell without row_key requires a single-row, untruncated result")
    return _num(ev.rows[0][ci])


def _row_match(row: tuple, cols: list[str], key: dict[str, Any]) -> bool:
    for k, v in key.items():
        if k.lower() not in cols:
            raise ClaimError(f"row_key column {k!r} not in evidence")
        if not _eq(row[cols.index(k.lower())], v):
            return False
    return True


def _round(d: Decimal, unit: str | None, expression: str) -> str:
    if expression == "pct_change" or (unit and unit.strip() in ("%", "percent", "pct")):
        q = Decimal("0.1")
    elif expression == "ratio":
        q = Decimal("0.0001")
    elif unit and unit.lower() in ("usd", "$", "dollars", "eur", "currency"):
        q = Decimal("0.01")
    elif d == d.to_integral_value():
        q = Decimal("1")
    else:
        q = Decimal("0.01")
    return str(d.quantize(q, rounding=ROUND_HALF_UP))


def format_display(value: str, unit: str | None, expression: str) -> str:
    d = Decimal(value)
    if expression == "pct_change" or (unit and unit.strip() in ("%", "percent", "pct")):
        return f"{d:+,.1f}%" if expression == "pct_change" else f"{d:,.1f}%"
    if unit and unit.lower() in ("usd", "$", "dollars"):
        sign = "-" if d < 0 else ""
        return f"{sign}${abs(d):,.2f}"
    if expression == "ratio":
        return f"{d:,.4f}"
    if d == d.to_integral_value():
        return f"{int(d):,}"
    return f"{d:,.2f}"


def verify_claim(spec: ClaimSpec, registry: EvidenceRegistry) -> VerifiedClaim:
    base = dict(claim_id=spec.claim_id, label=spec.label, expression=spec.expression, unit=spec.unit,
                period=spec.period, evidence_ids=sorted({o.evidence_id for o in spec.operands}))
    try:
        lo, hi = ARITY[spec.expression]
        if not lo <= len(spec.operands) <= hi:
            raise ClaimError(f"{spec.expression} takes {lo}-{hi} operands, got {len(spec.operands)}")
        snaps = {registry.get(o.evidence_id).snapshot_id for o in spec.operands if registry.get(o.evidence_id)}
        if len(snaps) > 1:
            raise ClaimError("operands come from different data snapshots")
        vals = [resolve_cell(o, registry) for o in spec.operands]
        if spec.expression in ("value", "sum"):
            out = sum(vals, Decimal("0"))
        elif spec.expression == "difference":
            out = vals[0] - vals[1]
        elif spec.expression == "ratio":
            if vals[1] == 0:
                raise ClaimError("zero denominator")
            out = vals[0] / vals[1]
        else:  # pct_change: operands [new, old]
            if vals[1] == 0:
                raise ClaimError("zero denominator in pct_change")
            out = (vals[0] - vals[1]) / abs(vals[1]) * 100
        value = _round(out, spec.unit, spec.expression)
        return VerifiedClaim(**base, value=value, display=format_display(value, spec.unit, spec.expression),
                             verified=True, operands=[str(v) for v in vals])
    except ClaimError as e:
        return VerifiedClaim(**base, value=None, display=None, verified=False, reason=str(e))


_PLACEHOLDER = re.compile(r"\{([A-Za-z0-9_\-]+)\}")
# numbers that are not 4-digit years and not part of an identifier/date
_BARE_NUMBER = re.compile(r"(?<![\w{.-])(?:\$\s?)?[-+]?\d[\d,]*(?:\.\d+)?%?(?![\w}])")
_YEAR = re.compile(r"^(19|20)\d\d$")


def render_text(text: str, claims: dict[str, VerifiedClaim]) -> tuple[str, list[str], list[str]]:
    """Substitute verified claims; strip unverified bare numbers.

    Returns (rendered_text, unknown_or_rejected_placeholders, stripped_numbers).
    """
    missing: list[str] = []
    stripped: list[str] = []

    def strip_numbers(segment: str) -> str:
        def repl(m: re.Match) -> str:
            tok = m.group(0)
            core = tok.strip("$ %+-").replace(",", "")
            if _YEAR.match(core) or (core.isdigit() and int(core) <= 31 and "$" not in tok and "%" not in tok
                                     and "." not in tok):
                return tok  # years and small ordinals/day numbers are allowed
            stripped.append(tok)
            return "[unverified number removed]"
        return _BARE_NUMBER.sub(repl, segment)

    out, last = [], 0
    for m in _PLACEHOLDER.finditer(text):
        before = strip_numbers(text[last:m.start()])
        last = m.end()
        c = claims.get(m.group(1))
        if c is not None and c.verified and c.display:
            # the display already carries its unit: drop a duplicate "$" before or "%" after
            if "$" in c.display[:2] and before.endswith("$"):
                before = before[:-1]
            if c.display.endswith("%") and text[last:last + 1] == "%":
                last += 1
            out += [before, c.display]
        else:
            missing.append(m.group(1))
            out += [before, "[unverified]"]
    out.append(strip_numbers(text[last:]))
    return "".join(out), missing, stripped
