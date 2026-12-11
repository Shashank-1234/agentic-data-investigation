"""BIRD benchmark prediction runner (no gold access) + scorer invocation in a separate process.

Writes runs/<run_id>/{manifest.json, predictions.jsonl, summary.json}; then, unless --no-score,
runs ``python -m benchmarks.evaluator.score`` as a subprocess (the only component that reads gold).
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from agentic_data.agent.model import FakeModelAdapter, ModelAdapter, ModelConfig, make_adapter
from agentic_data.agent.prompts import GENERATION_PROMPT_HASH
from agentic_data.agent.sql_graph import ARMS, SqlAgent
from agentic_data.catalog.embed import make_embedder
from agentic_data.catalog.store import CatalogStore
from agentic_data.execution.executor import SafeExecutor
from agentic_data.execution.registry import DatabaseRegistry

ROOT = Path(__file__).resolve().parents[1]


def load_pricing() -> dict[str, Any]:
    return yaml.safe_load((ROOT / "benchmarks/manifests/pricing.yaml").read_text())


def call_cost(pricing: dict, model_id: str, n_in: int, n_out: int) -> float | None:
    rates = pricing["models"].get(model_id)
    if not rates:
        return None
    return (n_in * rates["input"] + n_out * rates["output"]) / 1_000_000


def fake_model() -> ModelAdapter:
    """Harness smoke only: always proposes a trivially valid query. Never a reported result."""
    return FakeModelAdapter(lambda s, m, schema: {"sql": "SELECT 1", "intent_summary": "fake",
                                                  "assumptions": [], "required_tables": []})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--split", default="smoke")
    ap.add_argument("--provider", default=None, help="anthropic | fake (default from MODEL_PROVIDER)")
    ap.add_argument("--max-cost", type=float, default=None, help="MAX_RUN_COST_USD; stop scheduling at limit")
    ap.add_argument("--max-concurrency", type=int, default=4)
    ap.add_argument("--repeat-tag", default="", help="label for variance repeats")
    ap.add_argument("--no-evidence", action="store_true")
    ap.add_argument("--embedder", default="st")
    ap.add_argument("--no-score", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    splits = json.loads((ROOT / "benchmarks/manifests/bird_splits.json").read_text())
    ids: list[int] = splits[args.split][: args.limit] if args.limit else splits[args.split]
    questions = {r["question_id"]: r for r in map(json.loads, (ROOT / "data/bird/questions.jsonl").read_text().splitlines())}

    mcfg = ModelConfig.from_env()
    if args.provider:
        mcfg.provider = args.provider
    model = fake_model() if mcfg.provider == "fake" else make_adapter(mcfg)
    model_manifest = ({"provider": "fake", "model_id": "fake-model", "note": "HARNESS SMOKE ONLY - NOT A MODEL RESULT"}
                      if mcfg.provider == "fake" else mcfg.manifest())

    arm = ARMS[args.arm]
    registry = DatabaseRegistry.from_yaml(ROOT / "data/bird/registry.yaml", purpose="benchmark")
    needs_embed = arm.retrieval.mode.value in ("dense", "hybrid")
    embedder = make_embedder(args.embedder) if needs_embed else None
    catalog = CatalogStore(registry, ROOT / "data/catalog", embedder)
    snapshots = catalog.snapshots()
    executor = SafeExecutor(registry, snapshots)
    for db in snapshots:  # build/load indexes before timing
        catalog.retriever(db)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{stamp}_{args.arm}_{args.split}_{model_manifest['model_id']}{args.repeat_tag}_{uuid.uuid4().hex[:4]}"
    run_dir = ROOT / "runs" / run_id
    run_dir.mkdir(parents=True)
    pricing = load_pricing()
    manifest = {
        "run_id": run_id, "arm": args.arm, "split": args.split, "question_ids": ids,
        "dataset_manifest": "benchmarks/manifests/bird_minidev_sqlite.json",
        "splits_manifest": "benchmarks/manifests/bird_splits.json", "splits_seed": splits["seed"],
        "dialect": "sqlite", "evidence_policy": "off" if args.no_evidence else "dataset evidence fed",
        "model": model_manifest, "prompt_hash": GENERATION_PROMPT_HASH,
        "arm_config": {"retrieval": arm.retrieval.__dict__ | {"mode": arm.retrieval.mode.value},
                       "max_repairs": arm.max_repairs, "repair_mode": arm.repair_mode,
                       "limits": arm.limits.__dict__, "max_output_tokens": arm.max_output_tokens},
        "embedder": embedder.name if embedder else None,
        "catalog": json.loads(catalog.dump_manifest()),
        "max_cost_usd": args.max_cost, "max_concurrency": args.max_concurrency,
        "pricing_source": pricing["source"],
        "runtime": {"python": platform.python_version(), "platform": platform.platform()},
        "started_at": stamp,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))

    lock = threading.Lock()
    spent = {"usd": 0.0, "unknown_cost_calls": 0}
    stop = threading.Event()

    def run_one(qid: int) -> dict[str, Any]:
        q = questions[qid]
        if stop.is_set():
            return {"question_id": qid, "db_id": q["db_id"], "final_sql": None, "status": "not_run",
                    "error": "cost cap reached before scheduling"}
        agent = SqlAgent(catalog, executor, model, arm)
        t0 = time.monotonic()
        try:
            st = agent.run(q["db_id"], q["question"], None if args.no_evidence else (q["evidence"] or None))
        except Exception as e:  # noqa: BLE001 - every case gets an explicit record
            return {"question_id": qid, "db_id": q["db_id"], "final_sql": None, "status": "harness_error",
                    "error": f"{type(e).__name__}: {str(e)[:200]}", "latency_ms": (time.monotonic() - t0) * 1000}
        wall = (time.monotonic() - t0) * 1000
        usages = [e.get("usage") for e in st.get("trace", []) if e.get("usage")]
        n_in = sum(u[0] for u in usages)
        n_out = sum(u[1] for u in usages)
        model_ms = sum(u[2] for u in usages)
        cost = 0.0
        for u in usages:
            c = call_cost(pricing, u[3], u[0], u[1])
            if c is None:
                with lock:
                    spent["unknown_cost_calls"] += 1
            else:
                cost += c
        with lock:
            spent["usd"] += cost
            if args.max_cost is not None and spent["usd"] >= args.max_cost:
                stop.set()
        final_sql = None
        if st.get("final_query_id"):
            final_sql = next(r["sql"] for r in st["results"] if r["query_id"] == st["final_query_id"])
        elif st.get("candidate_sql") and st.get("status") != "policy_rejected":
            final_sql = st["candidate_sql"]  # last candidate still scored (counts as attempt)
        return {
            "question_id": qid, "db_id": q["db_id"], "status": st.get("status"),
            "stop_reason": st.get("stop_reason"), "final_sql": final_sql,
            "attempts": st.get("attempt", 0), "model_calls": st["budget"]["model_calls"],
            "queries": st["budget"]["queries"], "input_tokens": n_in, "output_tokens": n_out,
            "cost_usd": round(cost, 6), "latency_ms": round(wall, 1), "model_latency_ms": round(model_ms, 1),
            "retrieved_tables": st.get("retrieval", {}).get("tables"),
            "schema_tokens": st.get("retrieval", {}).get("tokens"),
            "full_schema_tokens": st.get("retrieval", {}).get("full_schema_tokens"),
            "retrieval_limitation": st.get("retrieval", {}).get("limitation"),
            "errors": st.get("validation_errors", []),
            "first_attempt_ok": bool(st.get("results")) and st["results"][0]["ok"],
            "assumptions": (st.get("generation") or {}).get("assumptions"),
        }

    t_start = time.monotonic()
    rows: dict[int, dict[str, Any]] = {}
    with ThreadPoolExecutor(args.max_concurrency) as pool:
        futs = {pool.submit(run_one, qid): qid for qid in ids}
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            rows[r["question_id"]] = r
            if i % 10 == 0 or i == len(ids):
                print(f"[{i}/{len(ids)}] spent=${spent['usd']:.4f}", flush=True)
    with open(run_dir / "predictions.jsonl", "w") as f:
        for qid in ids:
            f.write(json.dumps(rows[qid], default=str) + "\n")

    lat = sorted(r.get("latency_ms", 0) for r in rows.values())
    statuses: dict[str, int] = {}
    for r in rows.values():
        statuses[r["status"]] = statuses.get(r["status"], 0) + 1
    summary = {
        "run_id": run_id, "n": len(ids), "statuses": statuses,
        "complete": statuses.get("not_run", 0) == 0,
        "valid_sql_rate": round(sum(1 for r in rows.values() if r["status"] == "succeeded") / len(ids), 4),
        "policy_rejects": statuses.get("policy_rejected", 0),
        "total_cost_usd_estimate": round(spent["usd"], 4), "unknown_cost_calls": spent["unknown_cost_calls"],
        "input_tokens": sum(r.get("input_tokens", 0) for r in rows.values()),
        "output_tokens": sum(r.get("output_tokens", 0) for r in rows.values()),
        "latency_ms_p50": lat[len(lat) // 2] if lat else None,
        "latency_ms_p95": lat[max(0, int(len(lat) * 0.95) - 1)] if lat else None,
        "wall_s": round(time.monotonic() - t_start, 1),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    if not args.no_score:
        subprocess.run([sys.executable, "-m", "benchmarks.evaluator.score", "--run", str(run_dir)],
                       cwd=ROOT, check=False)
    print(f"run dir: {run_dir}")


if __name__ == "__main__":
    main()
