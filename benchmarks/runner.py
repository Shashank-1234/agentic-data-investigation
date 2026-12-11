"""BIRD benchmark prediction runner (no gold access) + scorer invocation in a separate process.

  python -m benchmarks.runner --arm D --split pilot5 --run-name pilot5_D_haiku

Writes runs/bird/<run_name>/{manifest.json, predictions.partial.jsonl, predictions.jsonl,
summary.json}. Re-running with the same --run-name resumes: finished cases are kept, unfinished
ones are re-run, and model calls already paid for are replayed from the response cache at no
cost. Every paid request passes the global spend ledger (agentic_data.agent.spend); the run stops
scheduling new cases as soon as a call is refused for budget. Then, unless --no-score, the
scorer runs in a separate process (the only component that reads gold).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agentic_data.agent.model import FakeModelAdapter, ModelAdapter, ModelConfig, make_adapter
from agentic_data.agent.prompts import GENERATION_PROMPT_HASH
from agentic_data.agent.sql_graph import ARMS, SqlAgent
from agentic_data.catalog.embed import make_embedder
from agentic_data.catalog.store import CatalogStore
from agentic_data.execution.executor import SafeExecutor
from agentic_data.execution.registry import DatabaseRegistry
from benchmarks.datasets import get as get_release

ROOT = Path(__file__).resolve().parents[1]


def fake_model() -> ModelAdapter:
    """Harness smoke only: always proposes a trivially valid query. Never a reported result."""
    return FakeModelAdapter(lambda s, m, schema: {"sql": "SELECT 1", "intent_summary": "fake",
                                                  "assumptions": [], "required_tables": []})


def resolve_ids(rel, split: str) -> list[int]:
    splits = json.loads(rel.splits.read_text())
    if split in splits and isinstance(splits[split], list):
        return list(splits[split])
    subsets = rel.splits.with_name(rel.splits.name.replace("splits", "subsets"))
    if subsets.exists():
        sub = json.loads(subsets.read_text())
        if split in sub:
            return list(sub[split]["ids"])
    raise SystemExit(f"unknown split/subset {split!r} for release {rel.name}")


def nearest_rank(sorted_vals: list[float], q: float) -> float | None:
    if not sorted_vals:
        return None
    return sorted_vals[max(0, math.ceil(q * len(sorted_vals)) - 1)]


def fingerprint(d: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--split", default="smoke")
    ap.add_argument("--release", default=None, help="original (default) | 2026")
    ap.add_argument("--run-name", default=None, help="stable name; re-running resumes")
    ap.add_argument("--provider", default=None, help="anthropic | fake (default from MODEL_PROVIDER)")
    ap.add_argument("--max-cost", type=float, default=None, help="per-run USD cap (global ledger cap always applies)")
    ap.add_argument("--max-concurrency", type=int, default=2)
    ap.add_argument("--repeat-tag", default="", help="variance repeat label (also bypasses response cache)")
    ap.add_argument("--no-evidence", action="store_true")
    ap.add_argument("--embedder", default="st")
    ap.add_argument("--no-score", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    rel = get_release(args.release)
    ids = resolve_ids(rel, args.split)
    ids = list(dict.fromkeys(ids))  # the original release repeats question_id 137 and 138 verbatim
    ids = ids[: args.limit] if args.limit else ids
    questions = {r["question_id"]: r for r in map(json.loads, rel.questions.read_text().splitlines())}

    mcfg = ModelConfig.from_env()
    if args.provider:
        mcfg.provider = args.provider
    if args.repeat_tag:
        mcfg.cache_namespace = f"repeat:{args.repeat_tag}"
    model = fake_model() if mcfg.provider == "fake" else make_adapter(mcfg)
    model_manifest = ({"provider": "fake", "model_id": "fake-model", "note": "HARNESS SMOKE ONLY - NOT A MODEL RESULT"}
                      if mcfg.provider == "fake" else mcfg.manifest())
    ledger = getattr(model, "ledger", None)
    if ledger is not None:
        if ledger.cap() is None:
            raise SystemExit("no spend cap in ledger: run `python -m agentic_data.agent.spend --set-cap USD` first")
        ledger.settle_stale()

    arm = ARMS[args.arm]
    registry = DatabaseRegistry.from_yaml(rel.registry, purpose="benchmark")
    needs_embed = arm.retrieval.mode.value in ("dense", "hybrid")
    embedder = make_embedder(args.embedder) if needs_embed else None
    catalog = CatalogStore(registry, ROOT / "data/catalog", embedder)
    snapshots = catalog.snapshots()
    executor = SafeExecutor(registry, snapshots)
    for db in {questions[q]["db_id"] for q in ids}:  # build/load indexes before timing
        catalog.retriever(db)

    config = {
        "arm": args.arm, "release": rel.name, "split": args.split, "question_ids": ids,
        "dataset_manifest": str(rel.manifest.relative_to(ROOT)),
        "dataset_manifest_sha256": hashlib.sha256(rel.manifest.read_bytes()).hexdigest(),
        "splits_manifest": str(rel.splits.relative_to(ROOT)),
        "splits_sha256": hashlib.sha256(rel.splits.read_bytes()).hexdigest(),
        "dialect": "sqlite", "evidence_policy": "off" if args.no_evidence else "dataset evidence fed",
        "model": model_manifest, "prompt_hash": GENERATION_PROMPT_HASH,
        "arm_config": {"retrieval": arm.retrieval.__dict__ | {"mode": arm.retrieval.mode.value},
                       "max_repairs": arm.max_repairs, "repair_mode": arm.repair_mode,
                       "limits": arm.limits.__dict__, "max_output_tokens": arm.max_output_tokens},
        "embedder": embedder.name if embedder else None, "repeat_tag": args.repeat_tag,
    }
    fp = fingerprint(config)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_name = args.run_name or f"{stamp}_{args.arm}_{args.split}_{model_manifest['model_id']}{args.repeat_tag}"
    run_dir = ROOT / "runs" / "bird" / run_name
    partial = run_dir / "predictions.partial.jsonl"
    done: dict[int, dict[str, Any]] = {}
    if (run_dir / "manifest.json").exists():
        old = json.loads((run_dir / "manifest.json").read_text())
        if old.get("config_fingerprint") != fp:
            raise SystemExit(f"{run_dir} exists with a different configuration; use a new --run-name")
        if partial.exists():
            for line in partial.read_text().splitlines():
                r = json.loads(line)
                done[r["question_id"]] = r
        print(f"resuming {run_name}: {len(done)}/{len(ids)} cases already finished", flush=True)
    else:
        run_dir.mkdir(parents=True)
        manifest = {"run_id": run_name, "config_fingerprint": fp, **config,
                    "catalog": json.loads(catalog.dump_manifest()), "max_cost_usd": args.max_cost,
                    "max_concurrency": args.max_concurrency,
                    "spend_ledger": str(ledger.path.relative_to(ROOT)) if ledger else None,
                    "global_cap_usd": ledger.cap() if ledger else None,
                    "pricing_source": ledger.pricing.source if ledger else None,
                    "runtime": {"python": platform.python_version(), "platform": platform.platform()},
                    "started_at": stamp}
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    if hasattr(model, "run_tag"):
        model.run_tag = run_name

    lock = threading.Lock()
    stop = threading.Event()

    def run_one(qid: int) -> dict[str, Any] | None:
        q = questions[qid]
        if stop.is_set():
            return None
        if ledger is not None and args.max_cost is not None and ledger.spent(run_name) >= args.max_cost:
            stop.set()
            return None
        agent = SqlAgent(catalog, executor, model, arm)
        t0 = time.monotonic()
        try:
            st = agent.run(q["db_id"], q["question"], None if args.no_evidence else (q["evidence"] or None))
        except Exception as e:  # noqa: BLE001 - every case gets an explicit record
            return {"question_id": qid, "db_id": q["db_id"], "final_sql": None, "status": "harness_error",
                    "error": f"{type(e).__name__}: {str(e)[:200]}", "latency_ms": (time.monotonic() - t0) * 1000}
        wall = (time.monotonic() - t0) * 1000
        usages = [e["usage"] for e in st.get("trace", []) if e.get("usage")]
        if any(len(u) > 7 and (u[7] or "").startswith("spend_cap") for u in usages) or \
                (st.get("stop_reason") or "").startswith("model:spend_cap"):
            stop.set()  # refused for budget: leave the case unfinished so a resume re-runs it
            return None
        final_sql = None
        if st.get("final_query_id"):
            final_sql = next(r["sql"] for r in st["results"] if r["query_id"] == st["final_query_id"])
        elif st.get("candidate_sql") and st.get("status") != "policy_rejected":
            final_sql = st["candidate_sql"]  # last candidate still scored (counts as attempt)
        ctx = st.get("schema_context") or ""
        exact = None
        if ctx and hasattr(model, "count_tokens_exact"):
            # measurement count: retried, and None (never an estimate) if the free endpoint fails
            exact = model.count_tokens_exact("", [{"role": "user", "content": ctx}])
        return {
            "question_id": qid, "db_id": q["db_id"], "difficulty": q["difficulty"], "status": st.get("status"),
            "stop_reason": st.get("stop_reason"), "final_sql": final_sql,
            "attempts": st.get("attempt", 0), "model_calls": len(usages),
            "model_calls_cached": sum(1 for u in usages if len(u) > 6 and u[6]),
            "queries": st["budget"]["queries"],
            "input_tokens": sum(u[0] for u in usages), "output_tokens": sum(u[1] for u in usages),
            "thinking_tokens": sum((u[5] or 0) for u in usages if len(u) > 5),
            "cost_usd": round(sum((u[4] or 0.0) for u in usages if len(u) > 4), 8),
            "models_served": sorted({u[3] for u in usages}),
            "model_errors": [u[7] for u in usages if len(u) > 7 and u[7]],
            "latency_ms": round(wall, 1), "model_latency_ms": round(sum(u[2] for u in usages), 1),
            "retrieved_tables": st.get("retrieval", {}).get("tables"),
            "schema_tokens_est": st.get("retrieval", {}).get("tokens"),
            "schema_tokens_exact": exact,
            "full_schema_tokens_est": st.get("retrieval", {}).get("full_schema_tokens"),
            "retrieval_limitation": st.get("retrieval", {}).get("limitation"),
            "errors": st.get("validation_errors", []),
            "first_attempt_ok": bool(st.get("results")) and st["results"][0]["ok"],
            "first_row_count": st["results"][0]["row_count"] if st.get("results") else None,
            "final_row_count": next((r["row_count"] for r in st.get("results", [])
                                     if r["query_id"] == st.get("final_query_id")), None),
            "result_reviews": st.get("result_reviews", 0), "review_kept": bool(st.get("review_kept")),
            "value_probes": sum(len(e.get("value_probes") or []) for e in st.get("trace", [])
                                if e.get("node") == "repair"),
            "first_sql": next((e.get("sql") for e in st.get("trace", []) if e.get("node") == "generate_sql"), None),
            "assumptions": (st.get("generation") or {}).get("assumptions"),
        }

    todo = [q for q in ids if q not in done]
    t_start = time.monotonic()
    with ThreadPoolExecutor(args.max_concurrency) as pool, open(partial, "a") as pf:
        futs = {pool.submit(run_one, qid): qid for qid in todo}
        for f in as_completed(futs):
            r = f.result()
            if r is None:
                continue
            with lock:
                done[r["question_id"]] = r
                pf.write(json.dumps(r, default=str) + "\n")
                pf.flush()
            spent = ledger.spent(run_name) if ledger else 0.0
            print(f"[{len(done)}/{len(ids)}] q{r['question_id']} {r['status']} calls={r.get('model_calls')} "
                  f"case=${r.get('cost_usd', 0):.5f} run=${spent:.5f}", flush=True)

    complete = all(q in done for q in ids)
    rows = [done.get(q) or {"question_id": q, "db_id": questions[q]["db_id"], "final_sql": None,
                            "status": "not_run", "error": "stopped before this case (budget or cap)"} for q in ids]
    with open(run_dir / "predictions.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    ran = [r for r in rows if r["status"] != "not_run"]
    lat = sorted(r.get("latency_ms", 0) for r in ran)
    statuses: dict[str, int] = {}
    for r in rows:
        statuses[r["status"]] = statuses.get(r["status"], 0) + 1
    costs = [r.get("cost_usd") or 0.0 for r in ran]
    summary = {
        "run_id": run_name, "n": len(ids), "finished": len(ran), "complete": complete, "statuses": statuses,
        "valid_sql_rate": round(sum(1 for r in rows if r["status"] == "succeeded") / len(ids), 4),
        "policy_rejects": statuses.get("policy_rejected", 0),
        "cost_usd_total": round(sum(costs), 6),
        "cost_usd_per_question_mean": round(sum(costs) / len(ran), 6) if ran else None,
        "cost_usd_per_question_max": round(max(costs), 6) if costs else None,
        "ledger_spent_this_run_usd": round(ledger.spent(run_name), 6) if ledger else 0.0,
        "model_calls": sum(r.get("model_calls", 0) for r in ran),
        "model_calls_cached": sum(r.get("model_calls_cached", 0) for r in ran),
        "input_tokens": sum(r.get("input_tokens", 0) for r in ran),
        "output_tokens": sum(r.get("output_tokens", 0) for r in ran),
        "thinking_tokens": sum(r.get("thinking_tokens", 0) for r in ran),
        "repaired_cases": sum(1 for r in ran if (r.get("attempts") or 0) > 0),
        "result_reviews": sum(r.get("result_reviews", 0) for r in ran),
        "reviews_kept": sum(1 for r in ran if r.get("review_kept")),
        "latency_ms_p50": nearest_rank(lat, 0.50),
        "latency_ms_p95": nearest_rank(lat, 0.95),
        "latency_rule": "nearest-rank: sorted[ceil(q*n)-1], all finished cases",
        "latency_ms_max": lat[-1] if lat else None,
        "wall_s_this_invocation": round(time.monotonic() - t_start, 1),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    if not args.no_score:
        subprocess.run([sys.executable, "-m", "benchmarks.evaluator.score", "--run", str(run_dir),
                        "--release", rel.name], cwd=ROOT, check=False)
    print(f"run dir: {run_dir}")


if __name__ == "__main__":
    main()
