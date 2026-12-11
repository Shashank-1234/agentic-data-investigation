"""Exact schema-context token counts for recorded runs (free count_tokens endpoint, no paid calls).

Rebuilds each case's schema context with the frozen retrieval config (deterministic), checks that
the tables match the run's recorded `retrieved_tables`, and counts it with the provider tokenizer.
A count that cannot be obtained is recorded as null, never estimated.

Run: python -m benchmarks.count_schema_tokens --arms A B D --out benchmarks/results/schema_tokens_heldout.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from agentic_data.agent.model import ModelConfig, make_adapter
from agentic_data.agent.sql_graph import ARMS
from agentic_data.catalog.embed import make_embedder
from agentic_data.catalog.store import CatalogStore
from agentic_data.execution.registry import DatabaseRegistry
from benchmarks.datasets import get as get_release

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=["A", "B", "D"])
    ap.add_argument("--cases-dir", default=str(ROOT / "benchmarks/results/heldout_cases"))
    ap.add_argument("--out", default=str(ROOT / "benchmarks/results/schema_tokens_heldout.json"))
    ap.add_argument("--pause-s", type=float, default=0.25)
    args = ap.parse_args()
    rel = get_release("original")
    questions = {r["question_id"]: r for r in map(json.loads, rel.questions.read_text().splitlines())}
    registry = DatabaseRegistry.from_yaml(rel.registry, purpose="benchmark")
    catalog = CatalogStore(registry, ROOT / "data/catalog", make_embedder("st"))
    model = make_adapter(ModelConfig.from_env())
    out: dict = {"tokenizer": f"Anthropic count_tokens ({model.model_id})", "unit": "schema context only",
                 "arms": {}}
    for arm in args.arms:
        cases = [json.loads(line) for line in Path(args.cases_dir, f"{arm}.jsonl").read_text().splitlines()]
        rows, mismatched, failed = {}, [], []
        for c in cases:
            q = questions[c["question_id"]]
            res = catalog.retrieve_context(q["db_id"], q["question"], ARMS[arm].retrieval, q.get("evidence"))
            if c.get("retrieved_tables") is not None and list(res.tables) != list(c["retrieved_tables"]):
                mismatched.append(c["question_id"])
            n = model.count_tokens_exact("", [{"role": "user", "content": res.context.text}])
            if n is None:
                failed.append(c["question_id"])
            rows[str(c["question_id"])] = n
            time.sleep(args.pause_s)
        vals = [v for v in rows.values() if v is not None]
        out["arms"][arm] = {"n": len(rows), "count_failures": failed, "table_mismatches_vs_run": mismatched,
                            "median": statistics.median(vals) if vals else None, "per_question": rows}
        print(arm, len(rows), "failed", len(failed), "mismatched", len(mismatched), "median", out["arms"][arm]["median"],
              flush=True)
    if "A" in out["arms"] and "D" in out["arms"]:
        a, d = out["arms"]["A"]["per_question"], out["arms"]["D"]["per_question"]
        red = sorted(100 * (1 - d[q] / a[q]) for q in a if a[q] and d.get(q))
        out["schema_context_reduction_D_vs_A"] = {
            "definition": "median over paired IDs of 100*(1 - D schema tokens / A schema tokens)",
            "paired_ids": len(red), "median_pct": round(statistics.median(red), 1)}
        print(out["schema_context_reduction_D_vs_A"])
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
