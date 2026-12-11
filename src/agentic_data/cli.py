"""`bi` command-line entry point.

  bi prepare            prepare BIRD Mini-Dev (SQLite) from downloaded official artifacts
  bi splits             (re)write frozen BIRD splits
  bi index --db ID      build/verify the FAISS index for a benchmark database (or --all)
  bi eval --arm D ...   run a benchmark arm (predictions) and score it in a separate process
  bi recall ...         schema-retrieval recall against gold (evaluator)
  bi controls           scorer validation controls (evaluator)
  bi demo-data          generate the synthetic commerce snapshots
  bi pg-setup           load commerce scenarios into PostgreSQL + create read-only role
  bi ask ...            one question from the terminal (query or investigate)
  bi demo-eval ...      frozen demo investigation evaluation (I0/I1/I2)
  bi serve              run the API + web UI
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _module(mod: str, args: list[str]) -> int:
    return subprocess.call([sys.executable, "-m", mod, *args], cwd=ROOT)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    passthrough = {
        "prepare": "benchmarks.prepare_bird",
        "splits": "benchmarks.splits",
        "eval": "benchmarks.runner",
        "score": "benchmarks.evaluator.score",
        "recall": "benchmarks.evaluator.retrieval_recall",
        "controls": "benchmarks.evaluator.controls",
        "demo-eval": "benchmarks.demo_eval",
        "pg-setup": "fixtures.commerce.pg_setup",
    }
    if cmd in passthrough:
        return _module(passthrough[cmd], rest)
    if cmd == "demo-data":
        return subprocess.call([sys.executable, str(ROOT / "fixtures/commerce/generate.py"),
                                "--out", str(ROOT / "data/fixtures/commerce"), *rest], cwd=ROOT)
    if cmd == "index":
        return _index(rest)
    if cmd == "ask":
        return _ask(rest)
    if cmd == "serve":
        import uvicorn

        host = os.environ.get("HOST", "127.0.0.1")
        port = int(os.environ.get("PORT", "8000"))
        uvicorn.run("agentic_data.api.app:factory", factory=True, host=host, port=port)
        return 0
    print(f"unknown command {cmd!r}\n{__doc__}")
    return 2


def _index(args: list[str]) -> int:
    import argparse

    from agentic_data.catalog.embed import make_embedder
    from agentic_data.catalog.store import CatalogStore
    from agentic_data.execution.registry import DatabaseRegistry

    ap = argparse.ArgumentParser(prog="bi index")
    ap.add_argument("--db", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--registry", default=str(ROOT / "data/bird/registry.yaml"))
    ap.add_argument("--purpose", default="benchmark")
    ap.add_argument("--embedder", default="st")
    a = ap.parse_args(args)
    reg = DatabaseRegistry.from_yaml(Path(a.registry), purpose=a.purpose)
    store = CatalogStore(reg, ROOT / "data/catalog", make_embedder(a.embedder))
    ids = reg.ids() if a.all or not a.db else [a.db]
    for db in ids:
        r = store.retriever(db)
        print(json.dumps({"db_id": db, "docs": len(r.docs), "embedder": r.dense.embedder_name if r.dense else None,
                          "schema_id": r.snapshot.schema_id}))
    return 0


def _ask(args: list[str]) -> int:
    import argparse

    from agentic_data.agent.model import make_adapter
    from agentic_data.agent.sql_graph import GraphConfig, SqlAgent
    from agentic_data.analysis.investigation import Investigator
    from agentic_data.catalog.embed import make_embedder
    from agentic_data.catalog.store import CatalogStore
    from agentic_data.execution.executor import SafeExecutor
    from agentic_data.execution.registry import DatabaseRegistry

    ap = argparse.ArgumentParser(prog="bi ask")
    ap.add_argument("question")
    ap.add_argument("--db", default="commerce_volume_west")
    ap.add_argument("--mode", choices=["query", "investigate"], default="investigate")
    ap.add_argument("--workflow", choices=["I0", "I1", "I2"], default="I2")
    ap.add_argument("--registry", default=os.environ.get("DEMO_REGISTRY", str(ROOT / "config/demo_registry.yaml")))
    a = ap.parse_args(args)
    reg = DatabaseRegistry.from_yaml(Path(a.registry), purpose="demo")
    catalog = CatalogStore(reg, ROOT / "runs/app/catalog", make_embedder("auto"))
    ex = SafeExecutor(reg, catalog.snapshots())
    model = make_adapter()
    if a.mode == "query":
        st = SqlAgent(catalog, ex, model, GraphConfig()).run(a.db, a.question)
        print(json.dumps({k: st.get(k) for k in ("status", "stop_reason", "candidate_sql", "results", "clarifying_question")},
                         indent=1, default=str))
    else:
        rep = Investigator(catalog, ex, model, on_event=lambda e: print(json.dumps(e, default=str), file=sys.stderr)).run(
            a.db, a.question, a.workflow)
        print(rep.model_dump_json(indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
