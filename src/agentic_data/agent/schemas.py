"""Pydantic contracts for model outputs. Model-written assumptions are not facts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SqlGeneration(BaseModel):
    sql: str = Field(description="One read-only SELECT/WITH query in the requested dialect, or empty")
    intent_summary: str = Field(description="One sentence: what the query computes")
    assumptions: list[str] = Field(default_factory=list)
    required_tables: list[str] = Field(default_factory=list)
    needs_clarification: bool = False
    clarifying_question: str | None = None


class ClaimSpec(BaseModel):
    """A numeric claim the model wants to make, expressed as a deterministic expression."""

    claim_id: str
    label: str = Field(description="Short human label, e.g. 'October net revenue'")
    expression: Literal["value", "sum", "difference", "ratio", "pct_change"]
    operands: list[CellRef] = Field(description="Cells used by the expression, in order")
    unit: str | None = None
    period: str | None = None


class CellRef(BaseModel):
    evidence_id: str = Field(description="Evidence/query ID the value comes from")
    column: str
    row_key: dict[str, str | int | float | None] | None = Field(
        default=None, description="Column->value filter selecting exactly one row; null for 1-row results"
    )
    aggregate: Literal["none", "sum_column"] = "none"


ClaimSpec.model_rebuild()


class PlannerDecision(BaseModel):
    action: Literal["query", "clarify", "finish", "incomplete"]
    rationale: str = Field(description="Short observable reason; not private reasoning")
    subquestions: list[str] = Field(
        default_factory=list,
        description="For action=query: 1-2 independent analytical subquestions, each answerable by one SQL query",
    )
    resolves: str | None = Field(default=None, description="Which hypothesis/check the queries resolve")
    metric_definition: str | None = Field(default=None, description="Resolved metric definition (from glossary)")
    period: str | None = Field(default=None, description="Resolved periods being compared")
    hypothesis_updates: list[HypothesisUpdate] = Field(default_factory=list)
    clarifying_question: str | None = None


class HypothesisUpdate(BaseModel):
    hypothesis: str
    status: Literal["untested", "supported", "contradicted", "inconclusive"]
    evidence_ids: list[str] = Field(default_factory=list)


PlannerDecision.model_rebuild()


class ChartRequest(BaseModel):
    evidence_id: str
    mark: Literal["bar", "line", "none"]
    x: str
    y: str
    title: str


class Synthesis(BaseModel):
    summary: str = Field(description="Answer in prose. Refer to numbers ONLY via {claim_id} placeholders")
    claims: list[ClaimSpec] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    chart: ChartRequest | None = None


class Finding(BaseModel):
    text: str = Field(description="Non-numeric conclusion; refer to numbers via {claim_id}")
    evidence_ids: list[str]
    kind: Literal["descriptive", "association", "limitation"] = "descriptive"


Synthesis.model_rebuild()


class IntentResolution(BaseModel):
    answerable: bool
    needs_clarification: bool
    clarifying_question: str | None = None
    metric_definition: str | None = Field(default=None, description="Glossary-grounded definition used")
    period: str | None = None
    comparison: str | None = None
    unauthorized: bool = Field(default=False, description="Request asks to modify data or access forbidden data")
    reason: str = ""


class FixedPlan(BaseModel):
    """I1 baseline: decomposition chosen once, up front, without observing results."""

    subquestions: list[str] = Field(description="Up to 4 analytical subquestions, each one SQL query")
    needs_clarification: bool = False
    clarifying_question: str | None = None
