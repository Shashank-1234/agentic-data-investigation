"""Live check of execution-guided repair after SQL errors (dev split only).

The real model rarely writes failing SQL, so the error-repair path is exercised by injecting a
broken first attempt: a query the model itself produced (and that was correct) on the dev split,
with one schema column renamed (-> unknown_column) or one aggregate misspelled (-> db_error).
Every repair call goes to the real model through the normal adapter and spend guard. Gold SQL is
used only afterwards, to score the repaired query (BIRD set equality), never in any prompt.

Run: python -m benchmarks.live_repair_check --source-run dev_D3_haiku --n 8
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from dataclasses import replace
from pathlib import Path

from agentic_data.agent.model import ModelConfig, ModelResponse, make_adapter
from agentic_data.agent.schemas import SqlGeneration
from agentic_data.agent.sql_graph import ARMS, SqlAgent
from agentic_data.catalog.embed import make_embedder
from agentic_data.catalog.store import CatalogStore
from agentic_data.execution.executor import SafeExecutor
from agentic_data.execution.registry import DatabaseRegistry
from benchmarks.datasets import get as get_release

ROOT = Path(__file__).resolve().parents[1]


class InjectFirst:
    """Returns a scripted broken generation for the first call, then defers to the real model."""

    def __init__(self, real, bad_sql: str):
        self.real, self.bad_sql, self.calls = real, bad_sql, 0
        self.provider, self.model_id = real.provider, real.model_id

    def generate(self, system, messages, schema, budget):
        self.calls += 1
        if self.calls == 1:
            gen = SqlGeneration(sql=self.bad_sql, intent_summary="injected broken attempt")
            return ModelResponse(parsed=gen, raw_text=gen.model_dump_json(), input_tokens=0, output_tokens=0,
                                 latency_ms=0.0, model_id="injected", provider="injected", cost_usd=0.0)
        return self.real.generate(system, messages, schema, budget)


def corrupt(sql: str, snap, kind: str) -> str | None:
    if kind == "unknown_column":
        for t in snap.tables:
            for c in t.columns:
                if len(c.name) > 3 and re.match(r"^[A-Za-z_]\w*$", c.name):
                    pat = re.compile(rf"(?<![\w\"`]){re.escape(c.name)}(?![\w\"`])")
                    if pat.search(sql):
                        return pat.sub(c.name + "_val", sql, count=1)
        return None
    m = re.search(r"\b(COUNT|SUM|AVG|MAX|MIN)\s*\(", sql, re.I)
    return sql[:m.start()] + m.group(1) + "X" + sql[m.start() + len(m.group(1)):] if m else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-run", default="dev_D3_haiku")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "benchmarks/results/live_repair_check.json"))
    args = ap.parse_args()
    rel = get_release("original")
    run = ROOT / "runs/bird" / args.source_run
    ex = json.loads((run / "per_case.json").read_text())
    preds = [json.loads(line) for line in (run / "predictions.jsonl").read_text().splitlines()]
    questions = {r["question_id"]: r for r in map(json.loads, rel.questions.read_text().splitlines())}
    gold = {r["question_id"]: r["SQL"] for r in map(json.loads, rel.gold.read_text().splitlines())}
    registry = DatabaseRegistry.from_yaml(rel.registry, purpose="benchmark")
    catalog = CatalogStore(registry, ROOT / "data/catalog", make_embedder("st"))
    executor = SafeExecutor(registry, catalog.snapshots())
    real = make_adapter(ModelConfig.from_env())
    cfg = replace(ARMS["D"], review_empty=False)  # isolate error repair from the empty-result review

    cases, kinds = [], ["unknown_column", "db_error"]
    for p in sorted(preds, key=lambda p: p["question_id"]):
        if not ex[str(p["question_id"])]["ex"] or not p.get("final_sql"):
            continue
        kind = kinds[len(cases) % 2]
        bad = corrupt(p["final_sql"], catalog.schema(p["db_id"]), kind)
        if bad and bad != p["final_sql"]:
            cases.append((p, kind, bad))
        if len(cases) >= args.n:
            break

    rows = []
    for p, kind, bad in cases:
        q = questions[p["question_id"]]
        model = InjectFirst(real, bad)
        st = SqlAgent(catalog, executor, model, cfg).run(q["db_id"], q["question"], q.get("evidence"))
        first_err = st["validation_errors"][0]["category"] if st.get("validation_errors") else None
        final_sql = next((r["sql"] for r in st["results"] if r["query_id"] == st.get("final_query_id")), None)
        correct = False
        if final_sql:
            conn = sqlite3.connect(f"file:{registry.get(q['db_id']).path}?mode=ro", uri=True)
            try:
                correct = set(conn.execute(final_sql).fetchall()) == set(conn.execute(gold[q["question_id"]]).fetchall())
            finally:
                conn.close()
        repairs = [e for e in st["trace"] if e["node"] == "repair"]
        rows.append({"question_id": q["question_id"], "db_id": q["db_id"], "injected": kind,
                     "first_error_category": first_err, "repair_calls": len(repairs),
                     "status": st["status"], "repaired_sql_executes": bool(final_sql), "correct_after_repair": correct,
                     "cost_usd": round(sum((e.get("usage") or [0] * 5)[4] or 0 for e in repairs), 7)})
        print(rows[-1], flush=True)
    out = {"check": "live error-repair with injected broken first attempt (dev split)",
           "model": real.model_id if hasattr(real, "model_id") else None, "source_run": args.source_run,
           "arm_config": "D (feedback repair, max 2), empty-result review disabled",
           "n": len(rows), "executes_after_repair": sum(r["repaired_sql_executes"] for r in rows),
           "correct_after_repair": sum(r["correct_after_repair"] for r in rows),
           "cost_usd": round(sum(r["cost_usd"] for r in rows), 6), "cases": rows}
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "cases"}, indent=1))


if __name__ == "__main__":
    main()
