"""Build the BIRD benchmark report from recorded runs (no model calls).

Reads runs/bird/<prefix>_<arm>_<model>/ (summary.json, score.json, per_case.json,
predictions.jsonl). Gold SQL is read here only to score first attempts for repair recovery.

Run: python -m benchmarks.report --prefix heldout --model haiku --out benchmarks/results/heldout_report.json
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import statistics
from pathlib import Path

from agentic_data.execution.registry import DatabaseRegistry
from benchmarks.datasets import get as get_release

ROOT = Path(__file__).resolve().parents[1]
PAIRS = [("A", "D", "full schema direct vs hybrid retrieval + FK closure + repair (headline)"),
         ("A", "C", "full schema vs hybrid retrieval, no repair"),
         ("B", "C", "dense vs hybrid retrieval, no repair"),
         ("C", "D", "repair effect on hybrid retrieval"),
         ("E", "D", "execution feedback vs blind resample at equal budget")]


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value on discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def nearest_rank(vals: list[float], q: float) -> float | None:
    s = sorted(vals)
    return s[max(0, math.ceil(q * len(s)) - 1)] if s else None


def load(run: Path) -> dict:
    preds = {r["question_id"]: r for r in map(json.loads, (run / "predictions.jsonl").read_text().splitlines())}
    ex = {int(k): v["ex"] for k, v in json.loads((run / "per_case.json").read_text()).items()}
    return {"summary": json.loads((run / "summary.json").read_text()),
            "score": json.loads((run / "score.json").read_text()), "preds": preds, "ex": ex,
            "manifest": json.loads((run / "manifest.json").read_text())}


def first_attempt_correct(p: dict, gold_sql: str, db_path: Path) -> bool | None:
    sql = p.get("first_sql")
    if not sql:
        return None
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        conn.set_progress_handler(None, 0)
        try:
            got = set(conn.execute(sql).fetchall())
        except sqlite3.Error:
            return False
        return got == set(conn.execute(gold_sql).fetchall())
    finally:
        conn.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="heldout")
    ap.add_argument("--model", default="haiku")
    ap.add_argument("--arms", nargs="*", default=["A", "B", "C", "D", "E"])
    ap.add_argument("--run", action="append", default=[], help="ARM=run_dir_name override, e.g. E=heldout_E2_haiku")
    ap.add_argument("--out", type=Path, default=ROOT / "benchmarks/results/heldout_report.json")
    args = ap.parse_args()
    rel = get_release("original")
    names = {a: f"{args.prefix}_{a}_{args.model}" for a in args.arms} | dict(r.split("=", 1) for r in args.run)
    runs = {a: load(ROOT / "runs/bird" / names[a]) for a in args.arms
            if (ROOT / "runs/bird" / names[a] / "score.json").exists()}
    from agentic_data.agent.spend import SpendLedger
    ledger = SpendLedger()
    ids = sorted(next(iter(runs.values()))["ex"])
    for a, r in runs.items():
        assert sorted(r["ex"]) == ids, f"arm {a} has a different question set"
    report: dict = {"prefix": args.prefix, "n": len(ids), "arms": {}, "paired": [], "notes": []}
    for a, r in runs.items():
        s, sc, preds = r["summary"], r["score"], r["preds"]
        preds = {q: p for q, p in preds.items() if q in r["ex"]}
        lat = [p.get("latency_ms", 0) / 1000 for p in preds.values() if p.get("status") != "not_run"]
        calls = sum(p.get("model_calls", 0) for p in preds.values())
        cached = sum(p.get("model_calls_cached", 0) for p in preds.values())
        fresh_lat = [p.get("latency_ms", 0) / 1000 for p in preds.values()
                     if p.get("status") != "not_run" and not p.get("model_calls_cached")]
        fresh = len(fresh_lat) >= 0.95 * len(lat)
        report["arms"][a] = {
            "official_ex_pct": sc["official"]["ex_total_pct"], "official_reconciled": sc["official"]["reconciled"],
            "per_case_ex": f"{sc['per_case_ex_correct']}/{sc['n_cases']}",
            "by_difficulty": {k: v for k, v in sc["by_difficulty"].items()},
            "missing_predictions": len(sc["missing_predictions"]),
            "statuses": {st: sum(1 for p in preds.values() if p.get("status") == st)
                         for st in sorted({p.get("status") for p in preds.values()})},
            "valid_sql_rate": round(sum(1 for p in preds.values() if p.get("status") == "succeeded") / len(ids), 4),
            "scoring_env": sc.get("scoring_env"),
            "run": names[a], "model_calls": calls, "model_calls_per_question": round(calls / len(ids), 3),
            "calls_replayed_from_identical_requests": cached,
            "repaired_cases": sum(1 for p in preds.values() if (p.get("attempts") or 0) > 0),
            "result_reviews": sum(p.get("result_reviews", 0) for p in preds.values()),
            "reviews_kept": sum(1 for p in preds.values() if p.get("review_kept")),
            "input_tokens": sum(p.get("input_tokens", 0) for p in preds.values()),
            "output_tokens": sum(p.get("output_tokens", 0) for p in preds.values()),
            "thinking_tokens": sum(p.get("thinking_tokens", 0) for p in preds.values()),
            "cost_usd_per_question_incl_replayed": round(sum(p.get("cost_usd") or 0 for p in preds.values()) / len(ids), 6),
            "actual_spend_usd_this_run": round(ledger.spent(names[a]), 6),
            "latency_s_p50": nearest_rank(fresh_lat, 0.5) if fresh else None,
            "latency_s_p95": nearest_rank(fresh_lat, 0.95) if fresh else None,
            "latency_note": (f"nearest-rank over {len(fresh_lat)} cases without replayed calls, concurrency 4"
                             if fresh else f"{len(lat) - len(fresh_lat)} cases replayed: latency not reported"),
            "schema_tokens_exact_median": statistics.median(
                [p["schema_tokens_exact"] for p in preds.values() if p.get("schema_tokens_exact")]),
            "retrieval_limitations": sum(1 for p in preds.values() if p.get("retrieval_limitation")),
            "model": r["manifest"]["model"].get("model_id"), "prompt_hash": r["manifest"].get("prompt_hash"),
        }
    for x, y, label in PAIRS:
        if x not in runs or y not in runs:
            continue
        ex_x, ex_y = runs[x]["ex"], runs[y]["ex"]
        both = sum(1 for q in ids if ex_x[q] and ex_y[q])
        only_x = sum(1 for q in ids if ex_x[q] and not ex_y[q])
        only_y = sum(1 for q in ids if ex_y[q] and not ex_x[q])
        report["paired"].append({"comparison": f"{y} vs {x}", "label": label, "n": len(ids), "both_correct": both,
                                 f"only_{x}": only_x, f"only_{y}": only_y,
                                 "delta_pct_points": round(100 * (only_y - only_x) / len(ids), 2),
                                 "mcnemar_exact_p": round(mcnemar_exact(only_x, only_y), 4)})
    recount = ROOT / "benchmarks/results/schema_tokens_heldout.json"
    if "A" in runs and "D" in runs:
        if args.prefix == "heldout" and recount.exists():  # exact recount (never estimated), see D29
            rc = json.loads(recount.read_text())["arms"]
            ta = {int(k): v for k, v in rc["A"]["per_question"].items()}
            td = {int(k): v for k, v in rc["D"]["per_question"].items()}
            for arm in ("A", "B", "D"):
                if arm in report["arms"] and arm in rc:
                    report["arms"][arm]["schema_tokens_exact_median"] = rc[arm]["median"]
            for arm in ("C", "E"):  # same retrieval config as D: identical contexts
                if arm in report["arms"]:
                    report["arms"][arm]["schema_tokens_exact_median"] = rc["D"]["median"]
                    report["arms"][arm]["schema_tokens_note"] = "identical retrieval config and contexts to D"
        else:
            ta = {q: runs["A"]["preds"][q].get("schema_tokens_exact") for q in ids}
            td = {q: runs["D"]["preds"][q].get("schema_tokens_exact") for q in ids}
        red = [100 * (1 - td[q] / ta[q]) for q in ids if ta.get(q) and td.get(q)]
        report["schema_context_reduction"] = {
            "definition": "median over paired IDs of 100*(1 - D schema tokens / A schema tokens); schema "
                          "context only, Anthropic count_tokens (claude-haiku-5-5), same serializer",
            "source": "benchmarks/results/schema_tokens_heldout.json" if recount.exists() else "run records",
            "paired_ids": len(red), "median_pct": round(statistics.median(red), 1),
            "p25_pct": round(nearest_rank(red, 0.25), 1), "p75_pct": round(nearest_rank(red, 0.75), 1),
            "A_full_context_truncated_cases": report["arms"]["A"]["retrieval_limitations"]}
    if "D" in runs:
        gold = {r["question_id"]: r["SQL"] for r in map(json.loads, rel.gold.read_text().splitlines())}
        registry = DatabaseRegistry.from_yaml(rel.registry, purpose="benchmark")
        triggered = [p for p in runs["D"]["preds"].values() if (p.get("attempts") or 0) > 0 or p.get("result_reviews")]
        rec = []
        for p in triggered:
            fa = first_attempt_correct(p, gold[p["question_id"]], registry.get(p["db_id"]).path)
            rec.append({"question_id": p["question_id"], "trigger": "empty_or_null_result" if p.get("result_reviews")
                        else (p["errors"][0]["category"] if p.get("errors") else "error"),
                        "first_attempt_correct": fa, "final_correct": bool(runs["D"]["ex"][p["question_id"]]),
                        "review_kept": p.get("review_kept")})
        report["repair"] = {
            "triggered_cases": len(rec),
            "recovered (first wrong -> final correct)": sum(1 for r in rec if r["first_attempt_correct"] is False and r["final_correct"]),
            "broken (first correct -> final wrong)": sum(1 for r in rec if r["first_attempt_correct"] and not r["final_correct"]),
            "unchanged_outcome": sum(1 for r in rec if bool(r["first_attempt_correct"]) == r["final_correct"]),
            "cases": rec}
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "repair"} | {"repair": {k: v for k, v in report.get("repair", {}).items() if k != "cases"}}, indent=1))


if __name__ == "__main__":
    main()
