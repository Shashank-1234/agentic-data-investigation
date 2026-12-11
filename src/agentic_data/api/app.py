"""FastAPI service for the demo (synthetic data only). No benchmark/eval endpoints are exposed.

GET  /catalogs                       registered demo databases (schema overview)
POST /session                        create a local session (cookie)
POST /runs                           {db_id, question, mode: query|investigate, parent_run_id?}
GET  /runs/{id}                      run status + report
GET  /runs/{id}/events               SSE progress stream
GET  /runs/{id}/queries/{query_id}   one evidence record (SQL, rows, provenance); ?format=csv
POST /runs/{id}/clarify              {answer} -> follow-up run with explicit context
POST /runs/{id}/cancel               request cancellation (budgets still enforced)
"""

from __future__ import annotations

import asyncio
import csv
import io
import os
import re
import secrets
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from agentic_data.agent.model import ModelAdapter, ModelConfig, make_adapter
from agentic_data.agent.sql_graph import GraphConfig, SqlAgent
from agentic_data.analysis.investigation import InvestigationConfig, Investigator
from agentic_data.api.store import RunStore
from agentic_data.catalog.embed import make_embedder
from agentic_data.catalog.retrieval import RetrievalConfig, RetrievalMode
from agentic_data.catalog.store import CatalogStore
from agentic_data.execution.executor import SafeExecutor
from agentic_data.execution.registry import DatabaseRegistry
from agentic_data.telemetry.trace import TraceWriter

ROOT = Path(__file__).resolve().parents[3]
TERMINAL = {"succeeded", "complete", "incomplete", "needs_clarification", "refused", "policy_rejected",
            "failed", "budget_exhausted", "cancelled"}


@dataclass
class Settings:
    registry_path: Path = field(default_factory=lambda: Path(os.environ.get("DEMO_REGISTRY", ROOT / "config/demo_registry.yaml")))
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("APP_DATA_DIR", ROOT / "runs/app")))
    runs_per_hour: int = field(default_factory=lambda: int(os.environ.get("RUNS_PER_HOUR", "30")))
    tokens_per_day: int = field(default_factory=lambda: int(os.environ.get("TOKENS_PER_SESSION_DAY", "600000")))
    max_question_chars: int = 1000
    embedder: str = field(default_factory=lambda: os.environ.get("EMBEDDER", "auto"))
    secure_cookie: bool = field(default_factory=lambda: os.environ.get("SECURE_COOKIE", "0") == "1")


class RunRequest(BaseModel):
    db_id: str = Field(max_length=64)
    question: str = Field(min_length=3, max_length=1000)
    mode: Literal["query", "investigate"] = "query"
    parent_run_id: str | None = Field(default=None, max_length=40)


class ClarifyRequest(BaseModel):
    answer: str = Field(min_length=1, max_length=500)


class AppState:
    def __init__(self, settings: Settings, model: ModelAdapter | None = None, embedder: Any = "default"):
        self.settings = settings
        self.registry = DatabaseRegistry.from_yaml(settings.registry_path, purpose="demo")
        emb = make_embedder(settings.embedder) if embedder == "default" else embedder
        self.catalog = CatalogStore(self.registry, settings.data_dir / "catalog", emb)
        self.executor = SafeExecutor(self.registry, self.catalog.snapshots())
        self.store = RunStore(settings.data_dir / "app.sqlite")
        self.traces = TraceWriter(settings.data_dir / "traces")
        self.pool = ThreadPoolExecutor(4)
        self.active: dict[str, Investigator] = {}
        self.cancelled: set[str] = set()
        self.model_error: str | None = None
        self.evidence: dict[str, dict[str, dict[str, Any]]] = {}
        if model is not None:
            self.model = model
        else:
            try:
                self.model = make_adapter(ModelConfig.from_env())
            except Exception as e:  # noqa: BLE001 - app still serves catalogs; runs report the error
                self.model = None  # type: ignore[assignment]
                self.model_error = f"model provider not configured: {type(e).__name__}"


def create_app(settings: Settings | None = None, model: ModelAdapter | None = None, embedder: Any = "default") -> FastAPI:
    settings = settings or Settings()
    app = FastAPI(title="agentic-data-investigation", docs_url=None, redoc_url=None)
    st = AppState(settings, model, embedder)
    app.state.s = st

    def session(request: Request) -> str:
        sid = request.cookies.get("sid") or request.headers.get("x-session-id")
        if not sid or not re.fullmatch(r"[A-Za-z0-9_\-]{20,64}", sid) or not st.store.session_exists(sid):
            raise HTTPException(401, "no session; POST /session first")
        return sid

    def owned_run(run_id: str, sid: str = Depends(session)) -> dict[str, Any]:
        run = st.store.get_run(run_id)
        if run is None or run["session_id"] != sid:
            raise HTTPException(404, "run not found")
        return run

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(ROOT / "web/index.html")

    @app.get("/healthz")
    def health() -> dict[str, Any]:
        creds = getattr(st.model, "has_credentials", lambda: st.model is not None)()
        return {"ok": True, "model_configured": bool(st.model is not None and creds)}

    @app.post("/session")
    def new_session(response: Response) -> dict[str, str]:
        sid = secrets.token_urlsafe(24)
        st.store.create_session(sid)
        response.set_cookie("sid", sid, httponly=True, samesite="strict", secure=settings.secure_cookie)
        return {"session_id": sid}

    @app.get("/catalogs")
    def catalogs() -> list[dict[str, Any]]:
        return st.catalog.summary()

    @app.post("/runs")
    def create_run(req: RunRequest, sid: str = Depends(session)) -> dict[str, Any]:
        if req.db_id not in st.registry:
            raise HTTPException(400, "unknown db_id")
        n_runs, _, _ = st.store.session_usage(sid, time.time() - 3600)
        if n_runs >= settings.runs_per_hour:
            raise HTTPException(429, "run rate limit reached")
        _, tokens, _ = st.store.session_usage(sid, time.time() - 86400)
        if tokens >= settings.tokens_per_day:
            raise HTTPException(429, "session token budget exhausted")
        question = " ".join(req.question.split())
        if req.parent_run_id:
            parent = st.store.get_run(req.parent_run_id)
            if parent is None or parent["session_id"] != sid:
                raise HTTPException(404, "parent run not found")
        run_id = "run_" + uuid.uuid4().hex[:16]
        st.store.create_run(run_id, sid, req.db_id, question, req.mode, req.parent_run_id)
        st.pool.submit(_execute_run, st, run_id, req.db_id, question, req.mode)
        return {"run_id": run_id, "status": "queued"}

    @app.get("/runs/{run_id}")
    def get_run(run: dict = Depends(owned_run)) -> dict[str, Any]:
        return {k: run[k] for k in ("run_id", "db_id", "question", "mode", "status", "parent_run_id", "report",
                                    "created_at", "updated_at")}

    @app.get("/runs/{run_id}/events")
    async def events(run: dict = Depends(owned_run)) -> EventSourceResponse:
        run_id = run["run_id"]

        async def gen():
            seq = 0
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline:
                for s, evt in st.store.events_after(run_id, seq):
                    seq = s
                    yield {"event": evt.get("kind", "event"), "id": str(s), "data": _json(evt)}
                    if evt.get("kind") == "run_finished":
                        return
                await asyncio.sleep(0.25)
        return EventSourceResponse(gen())

    @app.get("/runs/{run_id}/queries/{query_id}")
    def get_query(query_id: str, format: str = "json", run: dict = Depends(owned_run)) -> Response:
        ev = st.evidence.get(run["run_id"], {}).get(query_id)
        if ev is None and run.get("report"):
            ev = next((e for e in run["report"].get("evidence", []) if e["evidence_id"] == query_id), None)
        if ev is None:
            raise HTTPException(404, "query not found")
        if format == "csv":
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(ev["columns"])
            w.writerows(ev["rows"])
            return PlainTextResponse(buf.getvalue(), media_type="text/csv",
                                     headers={"Content-Disposition": f'attachment; filename="{query_id}.csv"'})
        return JSONResponse(ev)

    @app.post("/runs/{run_id}/clarify")
    def clarify(body: ClarifyRequest, run: dict = Depends(owned_run), sid: str = Depends(session)) -> dict[str, Any]:
        if run["status"] != "needs_clarification":
            raise HTTPException(409, "run is not awaiting clarification")
        q = f"{run['question']} (Clarification from the user: {' '.join(body.answer.split())})"
        return create_run(RunRequest(db_id=run["db_id"], question=q[:1000], mode=run["mode"],
                                     parent_run_id=run["run_id"]), sid)

    @app.post("/runs/{run_id}/cancel")
    def cancel(run: dict = Depends(owned_run)) -> dict[str, Any]:
        st.cancelled.add(run["run_id"])
        inv = st.active.get(run["run_id"])
        if inv is not None:
            inv.cancel()
        return {"run_id": run["run_id"], "cancel_requested": True}

    return app


def _json(obj: Any) -> str:
    import json

    return json.dumps(obj, default=str)


def _emit(st: AppState, run_id: str, evt: dict[str, Any]) -> None:
    evt = {"run_id": run_id, "t": round(time.time(), 3), **evt}
    st.store.add_event(run_id, evt)
    st.traces.write(run_id, evt)


def _execute_run(st: AppState, run_id: str, db_id: str, question: str, mode: str) -> None:
    st.store.update_run(run_id, "running")
    if st.model is None:
        _emit(st, run_id, {"kind": "run_finished", "status": "failed", "stop_reason": st.model_error})
        st.store.update_run(run_id, "failed", {"status": "failed", "stop_reason": st.model_error})
        return
    if run_id in st.cancelled:
        _emit(st, run_id, {"kind": "run_finished", "status": "cancelled", "stop_reason": "cancelled"})
        st.store.update_run(run_id, "cancelled", {"status": "cancelled"})
        return
    try:
        if mode == "investigate":
            inv = Investigator(st.catalog, st.executor, st.model, InvestigationConfig(),
                               on_event=lambda e: (st.store.add_event(run_id, {**e, "run_id": run_id}),
                                                   st.traces.write(run_id, e)))
            st.active[run_id] = inv
            rep = inv.run(db_id, question, "I2", run_id=run_id).model_dump(mode="json")
            st.active.pop(run_id, None)
            st.store.update_run(run_id, rep["status"], rep, rep["usage"]["input_tokens"] + rep["usage"]["output_tokens"])
            return
        rep = _single_query(st, run_id, db_id, question)
        st.store.update_run(run_id, rep["status"], rep, rep["usage"]["input_tokens"] + rep["usage"]["output_tokens"])
        _emit(st, run_id, {"kind": "run_finished", "status": rep["status"], "stop_reason": rep["stop_reason"]})
    except Exception as e:  # noqa: BLE001
        msg = f"{type(e).__name__}: {str(e)[:200]}"
        st.store.update_run(run_id, "failed", {"status": "failed", "stop_reason": msg})
        _emit(st, run_id, {"kind": "run_finished", "status": "failed", "stop_reason": msg})


def _single_query(st: AppState, run_id: str, db_id: str, question: str) -> dict[str, Any]:
    cfg = GraphConfig(retrieval=RetrievalConfig(mode=RetrievalMode.HYBRID), max_repairs=2,
                      repair_mode="feedback", benchmark=False)
    agent = SqlAgent(st.catalog, st.executor, st.model, cfg)
    _emit(st, run_id, {"kind": "run_started", "mode": "query"})
    s = agent.run(db_id, question, run_id=run_id)
    for e in s.get("trace", []):
        _emit(st, run_id, {"kind": "step", **{k: v for k, v in e.items() if k != "t"}})
    gen = s.get("generation") or {}
    usage = [e["usage"] for e in s.get("trace", []) if e.get("usage")]
    rep: dict[str, Any] = {
        "run_id": run_id, "workflow": "single_query", "db_id": db_id, "question": question,
        "status": s.get("status"), "stop_reason": s.get("stop_reason"),
        "clarifying_question": s.get("clarifying_question"),
        "intent_summary": gen.get("intent_summary"), "assumptions": gen.get("assumptions", []),
        "evidence": [], "claims": [], "chart": None, "limitations": [],
        "attempts": s.get("attempt", 0), "retrieval": s.get("retrieval"),
        "errors": s.get("validation_errors", []),
        "usage": {"input_tokens": sum(u[0] for u in usage), "output_tokens": sum(u[1] for u in usage),
                  "model_calls": s.get("budget", {}).get("model_calls"), "queries": s.get("budget", {}).get("queries")},
    }
    qid = s.get("final_query_id")
    if qid:
        r = agent.result(qid)
        ev = {"evidence_id": r.query_id, "subquestion": question, "sql": r.sql, "sql_hash": r.sql_hash,
              "snapshot_id": r.snapshot_id, "columns": r.columns, "rows": r.rows, "row_count": r.row_count,
              "truncated": r.truncated, "result_checksum": r.result_checksum, "duration_ms": r.duration_ms}
        rep["evidence"] = [ev]
        st.evidence.setdefault(run_id, {})[r.query_id] = ev
        if r.truncated:
            rep["limitations"].append("result preview truncated at display cap; totals over all rows are not shown")
        if r.row_count == 0:
            rep["limitations"].append("query returned no rows (a valid result, not necessarily an error)")
        if len(r.rows) == 1 and len(r.columns) == 1 and not r.truncated:
            try:
                v = Decimal(str(r.rows[0][0]))
                rep["claims"] = [{"claim_id": "value", "label": r.columns[0], "expression": "value",
                                  "value": str(v), "display": f"{v:,}", "evidence_ids": [r.query_id],
                                  "verified": True}]
            except (InvalidOperation, ValueError):
                pass
        if len(r.columns) == 2 and 1 < len(r.rows) <= 60 and not r.truncated:
            try:
                data = [{"x": row[0], "y": float(Decimal(str(row[1])))} for row in r.rows]
                rep["chart"] = {"mark": "bar", "title": gen.get("intent_summary") or question, "x": r.columns[0],
                                "y": r.columns[1], "evidence_id": r.query_id, "data": data, "truncated": False}
            except (InvalidOperation, ValueError, TypeError):
                pass
    return rep


app = None  # created lazily by `bi serve` / uvicorn factory


def factory() -> FastAPI:
    return create_app()
