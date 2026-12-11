"""Multi-query investigation workflows.

  I0  one-shot:  single SQL step + evidence-verified synthesis
  I1  fixed:     decomposition chosen once up front, all subquestions run, then synthesis
  I2  adaptive:  bounded observation-decision loop (LangGraph) choosing follow-ups from results

All three use the same single-query component (SqlAgent: retrieval, generation, validation,
execution, bounded repair) and draw from one shared RunBudget with atomic reservations.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from agentic_data.agent.budget import BudgetExhausted, BudgetLimits, RunBudget
from agentic_data.agent.model import CallBudget, ModelAdapter
from agentic_data.agent.schemas import FixedPlan, PlannerDecision, Synthesis
from agentic_data.agent.sql_graph import _UNAUTHORIZED_RE, GraphConfig, SqlAgent
from agentic_data.analysis import prompts as P
from agentic_data.analysis.charts import ChartSpec, build_chart
from agentic_data.analysis.claims import VerifiedClaim, render_text, verify_claim
from agentic_data.analysis.evidence import EvidenceRecord, EvidenceRegistry
from agentic_data.catalog.retrieval import RetrievalConfig, RetrievalMode
from agentic_data.catalog.store import CatalogStore
from agentic_data.execution.executor import SafeExecutor

EventSink = Callable[[dict[str, Any]], None]


@dataclass
class InvestigationConfig:
    max_subquestions: int = 4
    max_queries: int = 8  # total SQL attempts incl. repairs
    max_model_calls: int = 16
    max_tokens: int = 120_000
    wall_s: float = 60.0
    parallel: int = 2
    db_timeout_s: float = 5.0
    max_cost_usd: float | None = None
    evidence_rows: int = 15
    sql: GraphConfig = field(default_factory=lambda: GraphConfig(
        retrieval=RetrievalConfig(mode=RetrievalMode.HYBRID), max_repairs=2, repair_mode="feedback",
        benchmark=False))

    def limits(self) -> BudgetLimits:
        return BudgetLimits(max_model_calls=self.max_model_calls, max_queries=self.max_queries,
                            max_tokens=self.max_tokens, wall_s=self.wall_s,
                            db_timeout_s=self.db_timeout_s, max_cost_usd=self.max_cost_usd)


class Hypothesis(BaseModel):
    text: str
    status: Literal["untested", "supported", "contradicted", "inconclusive"] = "untested"
    evidence_ids: list[str] = []


class InvestigationReport(BaseModel):
    run_id: str
    workflow: str
    db_id: str
    question: str
    status: str  # complete | incomplete | needs_clarification | refused | failed
    stop_reason: str
    answer: str | None = None
    clarifying_question: str | None = None
    metric_definition: str | None = None
    period: str | None = None
    claims: list[VerifiedClaim] = []
    findings: list[dict[str, Any]] = []
    limitations: list[str] = []
    chart: ChartSpec | None = None
    evidence: list[dict[str, Any]] = []
    hypotheses: list[Hypothesis] = []
    decisions: list[dict[str, Any]] = []
    subquestions: list[dict[str, Any]] = []
    stripped_numbers: list[str] = []
    budget: dict[str, Any] = {}
    usage: dict[str, Any] = {}
    elapsed_s: float = 0.0


class InvState(TypedDict, total=False):
    question: str
    decisions: list[dict[str, Any]]
    subquestions: list[dict[str, Any]]
    hypotheses: list[dict[str, Any]]
    pending: list[str]
    status: str
    stop_reason: str
    clarifying_question: str | None
    metric_definition: str | None
    period: str | None
    non_progress: int


class Investigator:
    def __init__(self, catalog: CatalogStore, executor: SafeExecutor, model: ModelAdapter,
                 config: InvestigationConfig | None = None, on_event: EventSink | None = None):
        self.catalog = catalog
        self.executor = executor
        self.model = model
        self.config = config or InvestigationConfig()
        self.on_event = on_event or (lambda e: None)
        self.cancelled = False

    # ================================================================ public
    def run(self, db_id: str, question: str, workflow: str = "I2", run_id: str | None = None) -> InvestigationReport:
        self._ctx = _RunCtx(run_id or "inv_" + uuid.uuid4().hex[:12], db_id, question,
                            RunBudget.start(self.config.limits()), EvidenceRegistry(), time.monotonic())
        self._emit("run_started", workflow=workflow, db_id=db_id)
        if _UNAUTHORIZED_RE.search(question):
            return self._report(workflow, {"status": "refused", "stop_reason": "unauthorized_request"}, None)
        if workflow == "I0":
            state = self._one_shot(question)
        elif workflow == "I1":
            state = self._fixed(question)
        elif workflow == "I2":
            state = self._adaptive_graph().invoke({"question": question, "decisions": [], "subquestions": [],
                                                    "hypotheses": [], "pending": [], "status": "running",
                                                    "non_progress": 0}, {"recursion_limit": 60})
        else:
            raise ValueError(workflow)
        synth = None
        if state.get("status") in ("complete", "incomplete") and self._ctx.registry.all():
            synth = self._synthesize(question, state)
        elif state.get("status") == "incomplete" and not self._ctx.registry.all():
            state["stop_reason"] = state.get("stop_reason") or "no_evidence"
        return self._report(workflow, state, synth)

    def cancel(self) -> None:
        self.cancelled = True

    # ============================================================== helpers
    def _emit(self, kind: str, **data: Any) -> None:
        evt = {"t": round(time.time(), 3), "run_id": self._ctx.run_id, "kind": kind, **data}
        self._ctx.events.append(evt)
        self.on_event(evt)

    def _model_call(self, system: str, user: str, schema: type[BaseModel], max_out: int = 4096):
        b = self._ctx.budget
        b.reserve_model_call()
        resp = self.model.generate(system, [{"role": "user", "content": user}], schema,
                                   CallBudget(max_out, max(1.0, b.remaining_s())))
        b.record_tokens(resp.input_tokens, resp.output_tokens, resp.cost_usd or 0.0)
        self._ctx.usage.append((resp.input_tokens, resp.output_tokens, resp.latency_ms, resp.served_by or resp.model_id,
                                resp.cost_usd, resp.thinking_tokens, resp.cached, resp.error))
        if not resp.ok:
            raise RuntimeError(f"model:{resp.error}")
        return resp.parsed

    def _glossary(self) -> str:
        snap = self.catalog.schema(self._ctx.db_id)
        return "\n".join(f"- {t.term}: {t.definition}" for t in snap.glossary) or "(none provided)"

    def _schema_overview(self) -> str:
        snap = self.catalog.schema(self._ctx.db_id)
        lines = []
        for t in snap.tables:
            lines.append(f"{t.name}({', '.join(c.name for c in t.columns)})")
        return "\n".join(lines)

    def _evidence_text(self) -> str:
        recs = self._ctx.registry.all()
        if not recs:
            return "(no evidence yet)"
        return "\n".join(json.dumps(r.summary(self.config.evidence_rows), default=str) for r in recs)

    def _run_subquestion(self, sub: str) -> dict[str, Any]:
        """Same single-query component as the fast path, sharing the investigation budget."""
        agent = SqlAgent(self.catalog, self.executor, self.model, self.config.sql)
        self._emit("subquestion_started", subquestion=sub)
        try:
            st = agent.run(self._ctx.db_id, sub, budget=self._ctx.budget)
        except Exception as e:  # noqa: BLE001
            rec = {"subquestion": sub, "status": "failed", "error": f"{type(e).__name__}: {str(e)[:160]}"}
            self._emit("subquestion_finished", **rec)
            return rec
        for e in st.get("trace", []):
            if e.get("usage"):
                self._ctx.usage.append(tuple(e["usage"]))
        rec: dict[str, Any] = {"subquestion": sub, "status": st.get("status"), "stop_reason": st.get("stop_reason"),
                               "attempts": st.get("attempt", 0),
                               "assumptions": (st.get("generation") or {}).get("assumptions", []),
                               "queries": [{k: r[k] for k in ("query_id", "sql", "ok", "error_category", "duration_ms")}
                                           for r in st.get("results", [])]}
        qid = st.get("final_query_id")
        if qid:
            result = agent.result(qid)
            if result is not None:
                ev = self._ctx.registry.add(result, sub)
                rec["evidence_id"] = ev.evidence_id
                rec["sql"] = ev.sql
        self._emit("subquestion_finished", **{k: v for k, v in rec.items() if k != "queries"})
        return rec

    def _run_batch(self, subs: list[str]) -> list[dict[str, Any]]:
        if len(subs) == 1 or self.config.parallel <= 1:
            return [self._run_subquestion(s) for s in subs]
        with ThreadPoolExecutor(min(self.config.parallel, len(subs))) as tp:
            return list(tp.map(self._run_subquestion, subs))

    # ============================================================ workflows
    def _one_shot(self, question: str) -> dict[str, Any]:
        rec = self._run_subquestion(question)
        if rec.get("status") == "needs_clarification":
            return {"status": "needs_clarification", "stop_reason": "clarification",
                    "subquestions": [rec], "clarifying_question": None}
        ok = bool(rec.get("evidence_id"))
        return {"status": "complete" if ok else "incomplete", "stop_reason": "single_query" if ok else rec.get("stop_reason", "failed"),
                "subquestions": [rec], "decisions": [], "hypotheses": []}

    def _fixed(self, question: str) -> dict[str, Any]:
        try:
            plan: FixedPlan = self._model_call(P.FIXED_SYSTEM.format(max_sub=self.config.max_subquestions),
                                               P.FIXED_USER.format(question=question, glossary=self._glossary(),
                                                                   schema=self._schema_overview()), FixedPlan)
        except (BudgetExhausted, RuntimeError) as e:
            return {"status": "incomplete", "stop_reason": str(getattr(e, "reason", e)), "subquestions": []}
        if plan.needs_clarification:
            return {"status": "needs_clarification", "stop_reason": "clarification",
                    "clarifying_question": plan.clarifying_question, "subquestions": []}
        subs = plan.subquestions[: self.config.max_subquestions]
        self._emit("plan", subquestions=subs)
        records = []
        for i in range(0, len(subs), max(1, self.config.parallel)):
            if self._ctx.budget.exhausted_reason() or self.cancelled:
                break
            records.extend(self._run_batch(subs[i:i + self.config.parallel]))
        n_ok = sum(1 for r in records if r.get("evidence_id"))
        status = "complete" if n_ok == len(subs) and subs else "incomplete"
        return {"status": status, "stop_reason": "plan_executed" if status == "complete" else "partial_failure",
                "subquestions": records, "decisions": [{"action": "fixed_plan", "subquestions": subs}]}

    # ------------------------------------------------------- I2 (LangGraph)
    def _adaptive_graph(self):
        g = StateGraph(InvState)
        g.add_node("plan", self._plan_node)
        g.add_node("investigate", self._investigate_node)
        g.add_edge(START, "plan")
        g.add_conditional_edges("plan", lambda s: "investigate" if s.get("status") == "running" else END,
                                ["investigate", END])
        g.add_edge("investigate", "plan")
        return g.compile()

    def _plan_node(self, state: InvState) -> InvState:
        cfg, b = self.config, self._ctx.budget
        used = len(state.get("subquestions", []))
        if self.cancelled:
            return {"status": "incomplete", "stop_reason": "cancelled"}
        reason = b.exhausted_reason()
        if reason:
            return {"status": "incomplete", "stop_reason": f"budget:{reason}"}
        if b.queries >= cfg.max_queries:
            return {"status": "incomplete", "stop_reason": "budget:queries"}
        attempted = [s["subquestion"] for s in state.get("subquestions", [])]
        failed = [s["subquestion"] for s in state.get("subquestions", []) if not s.get("evidence_id")]
        user = P.PLANNER_USER.format(
            question=state["question"], glossary=self._glossary(), schema=self._schema_overview(),
            used=used, max_sub=cfg.max_subquestions, queries=b.queries, max_queries=cfg.max_queries,
            secs=int(b.remaining_s()), hypotheses=json.dumps(state.get("hypotheses", [])),
            attempted=json.dumps(attempted), failed=json.dumps(failed), evidence=self._evidence_text())
        try:
            d: PlannerDecision = self._model_call(P.PLANNER_SYSTEM.format(max_sub=cfg.max_subquestions),
                                                  user, PlannerDecision)
        except BudgetExhausted as e:
            return {"status": "incomplete", "stop_reason": f"budget:{e.reason}"}
        except RuntimeError as e:
            return {"status": "incomplete", "stop_reason": str(e)}
        hyps = _merge_hypotheses(state.get("hypotheses", []), d, self._ctx.registry)
        decision = d.model_dump()
        self._emit("decision", action=d.action, rationale=d.rationale, subquestions=d.subquestions,
                   resolves=d.resolves)
        upd: InvState = {"decisions": [*state.get("decisions", []), decision], "hypotheses": hyps}
        if d.metric_definition:
            upd["metric_definition"] = d.metric_definition
        if d.period:
            upd["period"] = d.period
        if d.action == "clarify":
            upd.update(status="needs_clarification", stop_reason="clarification",
                       clarifying_question=d.clarifying_question)
        elif d.action == "finish":
            if not self._ctx.registry.all():
                upd.update(status="incomplete", stop_reason="finish_without_evidence")
            else:
                upd.update(status="complete", stop_reason="sufficient_evidence")
        elif d.action == "incomplete":
            upd.update(status="incomplete", stop_reason="planner_blocked")
        else:
            remaining = cfg.max_subquestions - used
            seen = {_norm(s) for s in attempted}
            fresh = []
            for s in d.subquestions:
                if _norm(s) not in seen and _norm(s) not in {_norm(f) for f in fresh}:
                    fresh.append(s)
            fresh = fresh[: min(remaining, cfg.parallel)]
            if remaining <= 0:
                upd.update(status="incomplete" if not self._ctx.registry.all() else "complete",
                           stop_reason="subquestion_budget")
            elif not fresh:
                np_count = state.get("non_progress", 0) + 1
                upd["non_progress"] = np_count
                if np_count >= 2:
                    upd.update(status="incomplete", stop_reason="repeated_non_progress")
                else:
                    upd["pending"] = []
            else:
                upd["pending"] = fresh
                upd["non_progress"] = 0
        return upd

    def _investigate_node(self, state: InvState) -> InvState:
        subs = state.get("pending", [])
        records = self._run_batch(subs) if subs else []
        all_recs = [*state.get("subquestions", []), *records]
        # A policy rejection is terminal for the investigation: never retried as a bypass.
        if any(r.get("status") == "policy_rejected" for r in records):
            return {"subquestions": all_recs, "pending": [], "status": "incomplete",
                    "stop_reason": "policy_rejection"}
        if records and not any(r.get("evidence_id") for r in records):
            np_count = state.get("non_progress", 0) + 1
            upd: InvState = {"subquestions": all_recs, "pending": [], "non_progress": np_count}
            if np_count >= 2:
                upd.update(status="incomplete", stop_reason="repeated_non_progress")
            return upd
        return {"subquestions": all_recs, "pending": []}

    # ============================================================ synthesis
    def _synthesize(self, question: str, state: dict[str, Any]) -> dict[str, Any] | None:
        status = state.get("status", "incomplete")
        user = P.SYNTH_USER.format(question=question, status=status,
                                   hypotheses=json.dumps(state.get("hypotheses", [])),
                                   evidence=self._evidence_text())
        # Synthesis may use one reserved call even if the query budget is spent; tokens/wall still apply.
        b = self._ctx.budget
        b.limits.max_model_calls = max(b.limits.max_model_calls, b.model_calls + 1)
        try:
            syn: Synthesis = self._model_call(P.SYNTH_SYSTEM, user, Synthesis, max_out=6000)
        except (BudgetExhausted, RuntimeError) as e:
            self._emit("synthesis_failed", reason=str(getattr(e, "reason", e)))
            return None
        claims = {c.claim_id: verify_claim(c, self._ctx.registry) for c in syn.claims}
        answer, missing, stripped = render_text(syn.summary, claims)
        findings = []
        for f in syn.findings:
            text, m2, s2 = render_text(f.text, claims)
            missing += m2
            stripped += s2
            valid_ids = [e for e in f.evidence_ids if e in self._ctx.registry]
            findings.append({"text": text, "kind": f.kind, "evidence_ids": valid_ids,
                             "unsupported": not valid_ids})
        chart, chart_err = build_chart(syn.chart, self._ctx.registry)
        limitations = list(syn.limitations)
        if chart_err:
            limitations.append(f"chart omitted: {chart_err}")
        rejected = [c for c in claims.values() if not c.verified]
        if rejected:
            limitations.append(f"{len(rejected)} numeric claim(s) failed verification and were not rendered")
        if any(r.truncated for r in self._ctx.registry.all()):
            limitations.append("some evidence previews are truncated; no full-population claims drawn from them")
        self._emit("synthesized", claims=len(claims), rejected=len(rejected), stripped=len(stripped))
        return {"answer": answer, "claims": list(claims.values()), "findings": findings,
                "limitations": limitations, "chart": chart, "stripped": stripped, "missing": missing}

    def _report(self, workflow: str, state: dict[str, Any], synth: dict[str, Any] | None) -> InvestigationReport:
        ctx = self._ctx
        status = state.get("status", "failed")
        if status in ("complete", "incomplete") and synth is None and ctx.registry.all():
            status = "incomplete"
            state["stop_reason"] = (state.get("stop_reason") or "") + "+synthesis_failed"
        n_in = sum(u[0] for u in ctx.usage)
        n_out = sum(u[1] for u in ctx.usage)
        rep = InvestigationReport(
            run_id=ctx.run_id, workflow=workflow, db_id=ctx.db_id, question=ctx.question, status=status,
            stop_reason=state.get("stop_reason") or status, clarifying_question=state.get("clarifying_question"),
            metric_definition=state.get("metric_definition"), period=state.get("period"),
            evidence=[_evidence_public(r) for r in ctx.registry.all()],
            hypotheses=[Hypothesis(**h) for h in state.get("hypotheses", [])],
            decisions=state.get("decisions", []), subquestions=state.get("subquestions", []),
            budget=ctx.budget.to_state(),
            usage={"input_tokens": n_in, "output_tokens": n_out, "model_calls": ctx.budget.model_calls,
                   "queries": ctx.budget.queries, "model_ms": round(sum(u[2] for u in ctx.usage), 1),
                   "model_id": ctx.usage[0][3] if ctx.usage else None,
                   "cost_usd": round(sum((u[4] or 0.0) for u in ctx.usage if len(u) > 4), 8),
                   "thinking_tokens": sum((u[5] or 0) for u in ctx.usage if len(u) > 5),
                   "cached_calls": sum(1 for u in ctx.usage if len(u) > 6 and u[6]),
                   "model_errors": [u[7] for u in ctx.usage if len(u) > 7 and u[7]]},
            elapsed_s=round(time.monotonic() - ctx.t0, 2),
        )
        if synth:
            rep.answer = synth["answer"]
            rep.claims = synth["claims"]
            rep.findings = synth["findings"]
            rep.limitations = synth["limitations"]
            rep.chart = synth["chart"]
            rep.stripped_numbers = synth["stripped"]
        if status == "incomplete":
            rep.limitations = ["investigation incomplete: " + rep.stop_reason, *rep.limitations]
        self._emit("run_finished", status=rep.status, stop_reason=rep.stop_reason)
        return rep


@dataclass
class _RunCtx:
    run_id: str
    db_id: str
    question: str
    budget: RunBudget
    registry: EvidenceRegistry
    t0: float
    usage: list[tuple] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)


def _norm(s: str) -> str:
    return re.sub(r"\W+", " ", s.lower()).strip()


def _merge_hypotheses(current: list[dict[str, Any]], d: PlannerDecision, reg: EvidenceRegistry) -> list[dict[str, Any]]:
    by_text = {h["text"]: dict(h) for h in current}
    for u in d.hypothesis_updates:
        ids = [e for e in u.evidence_ids if e in reg]
        status = u.status
        if status in ("supported", "contradicted") and not ids:
            status = "inconclusive"  # status changes must cite real evidence
        by_text[u.hypothesis] = {"text": u.hypothesis, "status": status, "evidence_ids": ids}
    return list(by_text.values())


def _evidence_public(r: EvidenceRecord) -> dict[str, Any]:
    return {"evidence_id": r.evidence_id, "subquestion": r.subquestion, "sql": r.sql, "sql_hash": r.sql_hash,
            "snapshot_id": r.snapshot_id, "columns": list(r.columns), "rows": [list(x) for x in r.rows],
            "row_count": r.row_count, "truncated": r.truncated, "result_checksum": r.result_checksum,
            "duration_ms": r.duration_ms}
