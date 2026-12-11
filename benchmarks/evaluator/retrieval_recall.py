"""Schema-retrieval recall against gold SQL (evaluator-only: parses gold).

Reports table/column Recall@k pre- and post-closure, schema tokens, context reduction vs full
schema, retrieval latency and join-path coverage. Gold queries whose columns cannot be resolved
(alias/CTE ambiguity) are excluded from column recall only, with counts.

Run: python -m benchmarks.evaluator.retrieval_recall --split dev --modes dense lexical hybrid
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.qualify import qualify

from agentic_data.catalog.embed import make_embedder
from agentic_data.catalog.retrieval import RetrievalConfig, RetrievalMode
from agentic_data.catalog.store import CatalogStore
from agentic_data.execution.registry import DatabaseRegistry
from agentic_data.types import SchemaSnapshot
from benchmarks.evaluator.score import ROOT, load_gold


def gold_entities(sql: str, snap: SchemaSnapshot) -> tuple[set[str], set[tuple[str, str]] | None]:
    tree = sqlglot.parse_one(sql, read="sqlite")
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    canon = {t.name.lower(): t.name for t in snap.tables}
    tables = {canon[t.name.lower()] for t in tree.find_all(exp.Table)
              if t.name and t.name.lower() not in ctes and t.name.lower() in canon}
    schema = {t.name: {c.name: c.type or "TEXT" for c in t.columns} for t in snap.tables}
    try:
        q = qualify(tree.copy(), schema=schema, dialect="sqlite", validate_qualify_columns=True,
                    quote_identifiers=False)
    except Exception:  # noqa: BLE001
        return tables, None
    alias = {t.alias_or_name.lower(): canon.get(t.name.lower()) for t in q.find_all(exp.Table) if t.name}
    cols: set[tuple[str, str]] = set()
    for c in q.find_all(exp.Column):
        tname = alias.get((c.table or "").lower())
        if tname:
            tbl = snap.table(tname)
            col = tbl.column(c.name) if tbl else None
            if col:
                cols.add((tname, col.name))
    return tables, cols


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default=None)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--modes", nargs="*", default=["dense", "lexical", "hybrid"])
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--token-cap", type=int, default=4000)
    ap.add_argument("--embedder", default="st")
    ap.add_argument("--no-evidence", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    from benchmarks.datasets import get as get_release

    rel = get_release(args.release)
    splits = json.loads(rel.splits.read_text())
    ids = splits[args.split]
    questions = {r["question_id"]: r for r in map(json.loads, rel.questions.read_text().splitlines())}
    gold = load_gold(args.release)
    registry = DatabaseRegistry.from_yaml(rel.registry, purpose="benchmark")
    embedder = make_embedder(args.embedder) if any(m in ("dense", "hybrid") for m in args.modes) else None
    store = CatalogStore(registry, ROOT / "data/catalog", embedder)

    report: dict = {"split": args.split, "n": len(ids), "k": args.k, "token_cap": args.token_cap,
                    "embedder": embedder.name if embedder else None,
                    "evidence_in_query": not args.no_evidence, "modes": {}}
    for mode in args.modes:
        cfg = RetrievalConfig(mode=RetrievalMode(mode), k=args.k, token_cap=args.token_cap)
        t_pre, t_post, c_post, toks, reduct, lat, join_cov = [], [], [], [], [], [], []
        col_excluded = 0
        widened = 0
        for qid in ids:
            q = questions[qid]
            snap = store.schema(q["db_id"])
            gt, gc = gold_entities(gold[qid]["SQL"], snap)
            t0 = time.monotonic()
            res = store.retrieve_context(q["db_id"], q["question"], cfg,
                                         None if args.no_evidence else (q["evidence"] or None))
            lat.append((time.monotonic() - t0) * 1000)
            widened += int(res.widened)
            if gt:
                t_pre.append(len(gt & set(res.pre_closure_tables)) / len(gt))
                t_post.append(len(gt & set(res.tables)) / len(gt))
                if len(gt) > 1:
                    join_cov.append(1.0 if gt <= set(res.tables) else 0.0)
            if gc is None:
                col_excluded += 1
            elif gc:
                got = {(t, c) for t, cs in res.columns.items() for c in cs}
                c_post.append(len(gc & got) / len(gc))
            toks.append(res.context.tokens)
            reduct.append(1 - res.context.tokens / max(1, res.full_schema_tokens))
        lat_sorted = sorted(lat)
        report["modes"][mode] = {
            "table_recall_pre_closure": round(statistics.mean(t_pre), 4),
            "table_recall_post_closure": round(statistics.mean(t_post), 4),
            "all_gold_tables_present_rate": round(sum(1 for x in t_post if x == 1.0) / len(t_post), 4),
            "column_recall_post_closure": round(statistics.mean(c_post), 4) if c_post else None,
            "column_recall_n": len(c_post), "column_recall_excluded_unresolved": col_excluded,
            "join_path_coverage_multi_table": round(statistics.mean(join_cov), 4) if join_cov else None,
            "join_cases": len(join_cov),
            "schema_tokens_median": statistics.median(toks), "token_method": "estimate_chars_div_4",
            "context_reduction_median": round(statistics.median(reduct), 4),
            "latency_ms_p50": round(lat_sorted[len(lat) // 2], 2),
            "latency_ms_p95": round(lat_sorted[int(len(lat) * 0.95) - 1], 2),
            "widened_cases": widened,
        }
        print(mode, json.dumps(report["modes"][mode]), flush=True)
    out = args.out or ROOT / (f"benchmarks/results/retrieval_recall_{args.split}.json" if rel.name == "2026" else f"benchmarks/results/retrieval_recall_{rel.name}_{args.split}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
