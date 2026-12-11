"""Declarative, allowlisted chart specs built only from verified evidence columns.

No generated JS/Python is ever executed: the UI renders this JSON with its own fixed renderer.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from pydantic import BaseModel

from agentic_data.agent.schemas import ChartRequest
from agentic_data.analysis.evidence import EvidenceRegistry

MAX_POINTS = 60


class ChartSpec(BaseModel):
    mark: Literal["bar", "line"]
    title: str
    x: str
    y: str
    evidence_id: str
    data: list[dict[str, Any]]
    truncated: bool = False


def build_chart(req: ChartRequest | None, registry: EvidenceRegistry) -> tuple[ChartSpec | None, str | None]:
    if req is None or req.mark == "none":
        return None, None
    ev = registry.get(req.evidence_id)
    if ev is None:
        return None, "chart references unknown evidence"
    cols = [c.lower() for c in ev.columns]
    if req.x.lower() not in cols or req.y.lower() not in cols:
        return None, "chart columns not in evidence"
    xi, yi = cols.index(req.x.lower()), cols.index(req.y.lower())
    data = []
    for r in ev.rows[:MAX_POINTS]:
        try:
            y = float(Decimal(str(r[yi])))
        except (InvalidOperation, ValueError, TypeError):
            return None, "chart y column is not numeric"
        data.append({"x": r[xi], "y": y})
    title = req.title[:120]
    return ChartSpec(mark=req.mark, title=title, x=ev.columns[xi], y=ev.columns[yi],
                     evidence_id=ev.evidence_id, data=data,
                     truncated=ev.truncated or len(ev.rows) > MAX_POINTS), None
